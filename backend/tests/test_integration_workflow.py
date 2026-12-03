"""
Phase 8 integration test: the complete workflow from the project brief, through the API.

 1. train a baseline model      2. save it as joblib        3. upload the model
 4. upload reference data       5. upload new data          6. run analysis
 7. detect drift                8. generate predictions     9. evaluate performance (labels)
10. generate recommendation    11. generate report         12. download report / predictions
+ retrain, compare, approve, roll back, history, dashboard, persistence across restarts.
"""
import io

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.config import PROJECT_ROOT
from app.ml.synthetic_data import TASKS, generate_dataset
from tests.conftest import csv_bytes, joblib_bytes

SPEC = TASKS["regression"]


@pytest.fixture(scope="module")
def baseline_bytes():
    # 1-2. train a real baseline and serialise it
    train = generate_dataset("regression", 2500, 700)
    prep = ColumnTransformer([("num", StandardScaler(), SPEC.numeric_features),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), SPEC.categorical_features)])
    model = Pipeline([("preprocess", prep),
                      ("model", RandomForestRegressor(n_estimators=60, min_samples_leaf=5, random_state=0))])
    model.fit(train[SPEC.features], train[SPEC.target])
    return joblib_bytes(model)


def test_complete_workflow(client, baseline_bytes):
    # 3. upload model
    r = client.post("/api/models/upload", files={"file": ("energy.joblib", baseline_bytes, "x")},
                    data={"name": "Energy model"})
    assert r.status_code == 201, r.text
    model_id = r.json()["model"]["id"]
    v1 = r.json()["version"]["id"]

    # 4-5. upload datasets (reference linked to the model)
    ref = generate_dataset("regression", 1500, 701)
    new = generate_dataset("regression", 2000, 702, "covariate_drift")            # heat wave
    rid = client.post("/api/datasets/reference", files={"file": ("ref.csv", csv_bytes(ref), "text/csv")},
                      data={"model_id": model_id}).json()["id"]
    nid = client.post("/api/datasets/new", files={"file": ("new.csv", csv_bytes(new), "text/csv")}).json()["id"]
    assert client.get(f"/api/models/{model_id}").json()["reference_datasets"][0]["id"] == rid

    # 6-10. run analysis with labels
    r = client.post("/api/analyses", json={"model_id": model_id, "reference_dataset_id": rid,
                                           "new_dataset_id": nid, "target": "energy_kwh"})
    assert r.status_code == 201, r.text
    a = r.json()
    aid = a["id"]
    assert a["status"] == "completed"
    assert a["drift_status"] in {"Dataset Drift", "Partial Drift"}                        # 7
    res = a["result"]
    assert "temperature_c" in res["drift"]["drifted_features"]
    assert res["predictions"]["status"] == "Drift Detected"                               # 8
    assert a["performance_status"] == "Degradation Confirmed" and a["labels_available"]   # 9
    assert a["recommendation"] == "Retraining Recommended"                               # 10
    assert {"mae", "rmse", "r2"} <= {c["metric"] for c in res["performance"]["comparison"]}

    # 11-12. report and downloads
    rep = client.get(f"/api/analyses/{aid}/report")
    assert rep.status_code == 200
    report = rep.json()
    assert report["section_1_model"]["name"] == "Energy model"
    assert report["section_2_datasets"]["new"]["rows"] == 2000
    assert report["section_3_data_drift"]["overall_status"] == a["drift_status"]
    assert report["section_6_recommendation"]["status"] == "Retraining Recommended"
    assert report["section_7_retraining"]["performed"] is False
    assert any("trusted" in s.lower() for s in report["section_8_limitations"])
    csv = client.get(f"/api/analyses/{aid}/predictions")
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    preds = pd.read_csv(io.BytesIO(csv.content))
    assert len(preds) == 2000 and {"prediction", "error"} <= set(preds.columns)

    # stored in the database
    assert client.get("/api/analyses").json()["total"] == 1
    dash = client.get("/api/dashboard/summary").json()
    assert dash["drift_alerts"] == 1 and dash["retraining_recommendations"] == 1

    # retrain -> candidate version, active model unchanged
    r = client.post(f"/api/analyses/{aid}/retrain", json={"data_strategies": ["new_only", "combined"]})
    assert r.status_code == 201, r.text
    rt = r.json()
    assert rt["decision"] == "Recommend Replacement" and rt["candidate_value"] < rt["existing_value"]
    cand = rt["candidate_version_id"]
    detail = client.get(f"/api/models/{model_id}").json()
    assert detail["active_version"]["id"] == v1
    assert {v["id"]: v["status"] for v in detail["versions"]}[cand] == "candidate"
    assert client.get("/api/dashboard/summary").json()["pending_candidates"] == 1
    comp = client.get(f"/api/models/{model_id}/comparison").json()
    assert comp[0]["id"] == rt["id"] and comp[0]["result"]["comparison"]["requires_approval"] is True
    rep7 = client.get(f"/api/analyses/{aid}/report").json()["section_7_retraining"]
    assert rep7["decision"] == "Recommend Replacement" and rep7["candidate_status"] == "candidate"

    # PDF export of the same report, now including the retraining comparison
    pdf = client.get(f"/api/analyses/{aid}/report", params={"format": "pdf"})
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    from pypdf import PdfReader
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf.content)).pages)
    for heading in ("1. Model information", "2. Dataset information", "3. Data drift report", "4. Prediction report",
                    "5. Performance report", "6. Recommendation report", "7. Retraining report", "8. Limitations"):
        assert heading in text
    assert "Energy model" in text and "Recommend Replacement" in text and "Acceptance criteria" in text

    # approval: needs confirm; then replaces and archives
    r = client.post(f"/api/models/{model_id}/versions/{cand}/approve", json={"approver": "Ranjan", "confirm": False})
    assert r.status_code == 409
    r = client.post(f"/api/models/{model_id}/versions/{cand}/approve", json={"approver": "Ranjan", "confirm": True})
    assert r.status_code == 200
    d = r.json()
    assert d["active_version"]["id"] == cand and d["active_version"]["approved_by"] == "Ranjan"
    assert {v["id"]: v["status"] for v in d["versions"]}[v1] == "archived"

    # the old analysis cannot be retrained any more (based on an archived version)
    assert client.post(f"/api/analyses/{aid}/retrain", json={}).status_code == 409

    # the new active model performs better on the same new data
    r2 = client.post("/api/analyses", json={"model_id": model_id, "reference_dataset_id": rid,
                                            "new_dataset_id": nid, "target": "energy_kwh"}).json()
    assert r2["model_version_id"] == cand
    old_rmse = next(c for c in a["result"]["performance"]["comparison"] if c["metric"] == "rmse")["new"]
    new_rmse = next(c for c in r2["result"]["performance"]["comparison"] if c["metric"] == "rmse")["new"]
    assert new_rmse < old_rmse

    # rollback restores version 1
    r = client.post(f"/api/models/{model_id}/versions/{v1}/rollback", json={"actor": "Ranjan", "reason": "test"})
    assert r.status_code == 200 and r.json()["active_version"]["id"] == v1
    actions = [e["action"] for e in r.json()["audit_log"]]
    assert actions[:2] == ["registered_initial", "registered_candidate"] and "rolled_back_to" in actions

    # history and persistence: a fresh client on the same storage sees everything
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as again:
        h = again.get("/api/analyses").json()
        assert h["total"] == 2
        assert again.get(f"/api/analyses/{aid}").json()["result"]["analysis_id"] == aid


def test_persistence_affects_recommendation_priority(client, clf_model_bytes):
    """Drift in consecutive analyses is stored and used as history (persistence)."""
    mid = client.post("/api/models/upload", files={"file": ("m.joblib", clf_model_bytes, "x")}).json()["model"]["id"]
    ref = generate_dataset("classification", 800, 800)
    rid = client.post("/api/datasets/reference", files={"file": ("r.csv", csv_bytes(ref), "text/csv")}).json()["id"]
    priorities = []
    for i in range(3):
        new = generate_dataset("classification", 800, 801 + i, "covariate_drift").drop(columns=["default"])
        nid = client.post("/api/datasets/new", files={"file": ("n.csv", csv_bytes(new), "text/csv")}).json()["id"]
        # high dataset-drift threshold -> each analysis alone is only "Partial Drift" (medium priority)
        a = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid,
                                               "settings": {"multivariate_check": False,
                                                            "dataset_drift_share": 0.9}}).json()
        assert a["recommendation"] == "Investigate" and a["drift_status"] == "Partial Drift"
        priorities.append(a["priority"])
    assert priorities == ["medium", "medium", "high"]          # 3rd consecutive drift = persistent


# ------------------------------------------------------------------ failed workflow (project brief: "test both")
SAMPLE = PROJECT_ROOT / "data" / "sample"


def _upload(client, kind, path, name=None):
    with open(path, "rb") as fh:
        return client.post(f"/api/datasets/{kind}", files={"file": (path.name, fh, "text/csv")},
                           data={"name": name or path.stem})


def test_failed_workflow_with_real_invalid_files(client):
    """Each broken input is refused or recorded with a clear reason; nothing is silently accepted."""
    bad = SAMPLE / "invalid_examples"

    # broken model files are rejected and nothing is stored
    for f in ("corrupt_model.joblib", "not_a_model.joblib", "untrained_model.joblib"):
        r = client.post("/api/models/upload", files={"file": (f, (bad / f).read_bytes(), "x")})
        assert 400 <= r.status_code < 500 and r.json().get("detail"), f
    assert client.get("/api/models").json() == []

    # unreadable CSV files are rejected at upload
    for f in ("empty.csv", "malformed.csv", "duplicate_columns.csv"):
        assert 400 <= _upload(client, "new", bad / f).status_code < 500, f

    # valid model and reference
    r = client.post("/api/models/upload", files={"file": ("m.joblib", (SAMPLE / "classification" / "baseline_model.joblib")
                                                       .read_bytes(), "x")}, data={"name": "credit"})
    assert r.status_code == 201
    mid = r.json()["model"]["id"]
    rid = _upload(client, "reference", SAMPLE / "classification" / "reference.csv").json()["id"]

    # inputs that fail validation: the analysis is saved as invalid with the reason
    expected = {"missing_column.csv": "missing_columns", "wrong_labels.csv": "label_mismatch",
                "infinite_values.csv": "infinite_values"}
    for f, code in expected.items():
        nid = _upload(client, "new", bad / f).json()["id"]
        r = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid,
                                               "target": "default"})
        assert r.status_code == 422, f
        a = r.json()["analysis"]
        codes = [i["code"] for s in a["result"]["validation"]["sections"].values() for i in s["issues"]]
        assert a["status"] == "invalid" and code in codes, (f, codes)
        # the failure is reported, but there are no predictions and no retraining
        assert client.get(f"/api/analyses/{a['id']}/report", params={"format": "pdf"}).status_code == 200
        assert client.get(f"/api/analyses/{a['id']}/predictions").status_code == 409
        assert client.post(f"/api/analyses/{a['id']}/retrain", json={}).status_code == 409

    # a prediction-only analysis works, but retraining is refused without labels
    nid = _upload(client, "new", SAMPLE / "classification" / "new_covariate_drift_unlabeled.csv").json()["id"]
    a = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid}).json()
    assert a["status"] == "completed" and a["performance_status"] == "Not Evaluated"
    r = client.post(f"/api/analyses/{a['id']}/retrain", json={})
    assert r.status_code == 409 and r.json()["code"] == "labels_required"

    # every attempt is in the history, and the active model was never changed
    hist = client.get("/api/analyses").json()
    assert hist["total"] == 4 and sum(i["status"] == "invalid" for i in hist["items"]) == 3
    detail = client.get(f"/api/models/{mid}").json()
    assert len(detail["versions"]) == 1 and detail["active_version"]["version_number"] == 1
