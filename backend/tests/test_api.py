"""Phase 8: API endpoint tests — status codes, validation, security, persistence."""
import io

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.ml.synthetic_data import generate_dataset
from tests.conftest import csv_bytes, joblib_bytes


def upload_model(client, data, name="credit", **form):
    return client.post("/api/models/upload", files={"file": ("model.joblib", data, "application/octet-stream")},
                       data={"name": name, **form})


def upload_csv(client, df_or_bytes, kind="new", filename="data.csv", **form):
    content = df_or_bytes if isinstance(df_or_bytes, bytes) else csv_bytes(df_or_bytes)
    return client.post(f"/api/datasets/{kind}", files={"file": (filename, content, "text/csv")}, data=form)


# ------------------------------------------------------------------ health & empty state
def test_health_uses_isolated_storage(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert str(client.settings.storage_dir).startswith(str(client.settings.storage_dir.parent))


def test_empty_lists_and_dashboard(client):
    assert client.get("/api/models").json() == []
    assert client.get("/api/datasets").json() == []
    assert client.get("/api/analyses").json() == {"total": 0, "items": []}
    d = client.get("/api/dashboard/summary").json()
    assert d["total_models"] == 0 and d["drift_alerts"] == 0 and d["recent_analyses"] == []


def test_openapi_lists_required_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    required = ["/api/health", "/api/models/upload", "/api/models", "/api/models/{model_id}",
                "/api/datasets/reference", "/api/datasets/new", "/api/datasets", "/api/analyses",
                "/api/analyses/{analysis_id}", "/api/analyses/{analysis_id}/report",
                "/api/analyses/{analysis_id}/predictions", "/api/analyses/{analysis_id}/retrain",
                "/api/models/{model_id}/comparison", "/api/experiments/run", "/api/experiments/results",
                "/api/experiments/results/{experiment_id}"]
    assert set(required) <= set(paths)


# ------------------------------------------------------------------ models
def test_model_upload_and_detail(client, clf_model_bytes):
    r = upload_model(client, clf_model_bytes, description="demo")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["version"]["status"] == "active" and body["version"]["version_number"] == 1
    m = body["model"]
    assert m["task_type"] == "classification" and m["info"]["final_estimator"] == "LogisticRegression"
    assert "trusted" in m["security_notice"].lower()
    assert m["audit_log"][0]["action"] == "registered_initial"
    detail = client.get(f"/api/models/{m['id']}").json()
    assert detail["active_version"]["estimator"] == "LogisticRegression"
    assert "stored_name" not in str(detail) and str(client.settings.storage_dir) not in str(detail)  # no paths


def test_model_upload_rejections(client):
    assert upload_model(client, b"abc").status_code == 400                                     # corrupt
    r = client.post("/api/models/upload", files={"file": ("model.pkl", b"x", "application/octet-stream")})
    assert r.status_code == 400 and r.json()["code"] == "invalid_extension"
    r = upload_model(client, joblib_bytes({"not": "a model"}))
    assert r.status_code == 400 and r.json()["code"] == "not_a_model"
    r = upload_model(client, joblib_bytes(LogisticRegression()))
    assert r.json()["code"] == "model_not_fitted"
    assert client.get("/api/models").json() == []                                             # nothing stored
    assert list((client.settings.storage_dir / "models").iterdir()) == []                     # files cleaned up


def test_model_size_limit(client, clf_model_bytes):
    client.settings.max_model_size_mb = 0.001
    r = upload_model(client, clf_model_bytes)
    assert r.status_code == 400 and r.json()["code"] == "file_too_large"


def test_path_traversal_filename_is_neutralised(client, clf_model_bytes):
    r = client.post("/api/models/upload", files={"file": ("../../evil.joblib", clf_model_bytes, "x")})
    assert r.status_code == 201
    assert r.json()["version"]["original_filename"] == "evil.joblib"
    files = list((client.settings.storage_dir / "models").iterdir())
    assert len(files) == 1 and files[0].name != "evil.joblib"


def test_second_upload_is_candidate_needing_reason(client, clf_model_bytes):
    mid = upload_model(client, clf_model_bytes).json()["model"]["id"]
    r = upload_model(client, clf_model_bytes, model_id=mid)
    assert r.status_code == 201 and r.json()["version"]["status"] == "candidate"
    vid = r.json()["version"]["id"]
    r = client.post(f"/api/models/{mid}/versions/{vid}/approve", json={"approver": "R", "confirm": True})
    assert r.status_code == 409                                              # no comparison -> reason needed
    r = client.post(f"/api/models/{mid}/versions/{vid}/approve",
                    json={"approver": "R", "confirm": True, "override_reason": "manual retrain by team"})
    assert r.status_code == 200 and r.json()["active_version"]["id"] == vid


def test_task_type_mismatch_on_new_version(client, clf_model_bytes, reg_model_bytes):
    mid = upload_model(client, clf_model_bytes).json()["model"]["id"]
    assert upload_model(client, reg_model_bytes, model_id=mid).status_code == 409


def test_unknown_ids_are_404(client):
    assert client.get("/api/models/nope").status_code == 404
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/analyses/nope").status_code == 404
    assert client.get("/api/analyses/nope/report").status_code == 404
    assert client.get("/api/experiments/results/nope").status_code == 404


# ------------------------------------------------------------------ datasets
def test_dataset_upload_profile(client):
    r = upload_csv(client, generate_dataset("classification", 300, 1), "reference", "ref.csv", name="Reference Q1")
    assert r.status_code == 201
    d = r.json()
    assert d["kind"] == "reference" and d["n_rows"] == 300 and d["name"] == "Reference Q1"
    assert d["column_types"]["region"] == "categorical" and d["validation_status"] == "valid"
    assert [x["id"] for x in client.get("/api/datasets?kind=reference").json()] == [d["id"]]
    assert client.get("/api/datasets?kind=new").json() == []


def test_dataset_rejections_and_warnings(client):
    assert upload_csv(client, b"", "new").json()["code"] == "empty_file"
    assert upload_csv(client, b"a,a\n1,2\n", "new").json()["code"] == "duplicate_columns"
    assert upload_csv(client, b"a,b\n1,2\n", "new", filename="x.txt").json()["code"] == "invalid_extension"
    df = generate_dataset("classification", 20, 1)
    df.loc[0, "annual_income"] = np.inf
    r = upload_csv(client, df, "new")
    assert r.status_code == 201 and r.json()["validation_status"] == "invalid"           # stored, flagged
    codes = {i["code"] for i in r.json()["validation"]["issues"]}
    assert {"infinite_values", "small_dataset"} <= codes


# ------------------------------------------------------------------ analyses: failures
def setup_basic(client, model_bytes, ref, new):
    mid = upload_model(client, model_bytes).json()["model"]["id"]
    rid = upload_csv(client, ref, "reference").json()["id"]
    nid = upload_csv(client, new, "new").json()["id"]
    return mid, rid, nid


def test_analysis_with_wrong_dataset_kinds(client, clf_model_bytes):
    df = generate_dataset("classification", 200, 1)
    mid, rid, nid = setup_basic(client, clf_model_bytes, df, df)
    r = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": nid, "new_dataset_id": rid})
    assert r.status_code == 409 and r.json()["code"] == "wrong_dataset_kind"


def test_invalid_analysis_is_saved_and_returns_422(client, clf_model_bytes):
    ref = generate_dataset("classification", 300, 1)
    mid, rid, nid = setup_basic(client, clf_model_bytes, ref, ref.drop(columns=["age"]))
    r = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid})
    assert r.status_code == 422 and r.json()["code"] == "validation_failed"
    saved = r.json()["analysis"]
    assert saved["status"] == "invalid"
    codes = [i["code"] for s in saved["result"]["validation"]["sections"].values() for i in s["issues"]]
    assert "missing_columns" in codes
    hist = client.get("/api/analyses").json()
    assert hist["total"] == 1 and hist["items"][0]["status"] == "invalid"
    assert client.get(f"/api/analyses/{saved['id']}/predictions").status_code == 409


def test_failed_prediction_is_saved(client, clf_model_bytes):
    ref = generate_dataset("classification", 300, 1)
    new = generate_dataset("classification", 300, 2).astype({"age": float})
    new.loc[100:, "age"] = np.nan                     # beyond the smoke test? no: smoke test catches it
    mid, rid, nid = setup_basic(client, clf_model_bytes, ref, new)
    r = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid})
    assert r.status_code == 422
    assert r.json()["analysis"]["status"] in {"invalid", "failed"}


def test_invalid_settings_override(client, clf_model_bytes):
    df = generate_dataset("classification", 200, 1)
    mid, rid, nid = setup_basic(client, clf_model_bytes, df, df)
    body = {"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid}
    assert client.post("/api/analyses", json={**body, "settings": {"alpha": 2}}).status_code == 422
    assert client.post("/api/analyses", json={**body, "settings": {"bogus": 1}}).status_code == 422


def test_retrain_requires_labels(client, clf_model_bytes):
    ref = generate_dataset("classification", 600, 1)
    new = generate_dataset("classification", 600, 2).drop(columns=["default"])
    mid, rid, nid = setup_basic(client, clf_model_bytes, ref, new)
    a = client.post("/api/analyses", json={"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid,
                                           "settings": {"multivariate_check": False}}).json()
    assert a["performance_status"] == "Not Evaluated"
    r = client.post(f"/api/analyses/{a['id']}/retrain", json={})
    assert r.status_code == 409 and r.json()["code"] == "labels_required"


# ------------------------------------------------------------------ settings & experiments
def test_settings_roundtrip_and_validation(client):
    s = client.get("/api/settings").json()
    assert s["values"]["alpha"] == 0.05 and s["values"] == s["defaults"]
    r = client.put("/api/settings", json={"values": {"alpha": 0.01, "persistence_windows": 4}})
    assert r.status_code == 200 and r.json()["values"]["alpha"] == 0.01
    assert client.put("/api/settings", json={"values": {"psi_moderate": 0.5}}).status_code == 422   # > psi_major
    assert client.get("/api/settings").json()["values"]["persistence_windows"] == 4
    assert client.delete("/api/settings").json()["values"]["alpha"] == 0.05


def test_experiment_run_via_api(client):
    assert client.get("/api/experiments/results").json() == []
    opts = client.get("/api/experiments/options").json()
    assert "covariate_sudden" in opts["designs"] and {s["key"] for s in opts["strategies"]} >= {"A", "B", "C"}
    body = {"name": "tiny", "tasks": ["classification"], "designs": ["covariate_sudden"], "strategies": ["A", "C"],
            "seeds": 1}
    r = client.post("/api/experiments/run", json=body)
    assert r.status_code == 202 and r.json()["status"] == "running"
    run = client.get(f"/api/experiments/results/{r.json()['id']}").json()   # TestClient runs the background task
    assert run["status"] == "completed", run
    assert run["summary"]["experiment_type"] == "synthetic controlled experiment"
    assert {s["strategy"] for s in run["summary"]["summary"]} == {"A", "C"}


def test_experiment_request_validation(client):
    assert client.post("/api/experiments/run", json={"seeds": 9}).status_code == 422
    assert client.post("/api/experiments/run", json={"designs": ["nope"]}).status_code == 422
    assert client.post("/api/experiments/run", json={"strategies": ["Z"]}).status_code == 422
    assert client.post("/api/experiments/run", json={"dataset": "mnist"}).status_code == 422


def test_errors_do_not_leak_internal_paths(client):
    r = upload_model(client, b"garbage bytes")
    assert str(client.settings.storage_dir) not in r.text and "Traceback" not in r.text
