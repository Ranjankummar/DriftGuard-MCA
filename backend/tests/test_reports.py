"""Phase 11: report exports — PDF and JSON reports, prediction CSV."""
import io

import pandas as pd
import pytest
from pypdf import PdfReader

from app.ml.synthetic_data import generate_dataset
from app.services.pdf_report import clean, fmt, fmt_p, render_pdf
from tests.conftest import csv_bytes
from tests.test_api import setup_basic

SECTIONS = ("1. Model information", "2. Dataset information", "3. Data drift report", "4. Prediction report",
            "5. Performance report", "6. Recommendation report", "7. Retraining report", "8. Limitations")


def pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)


def run_analysis(client, model_bytes, ref, new, target=None):
    mid, rid, nid = setup_basic(client, model_bytes, ref, new)
    body = {"model_id": mid, "reference_dataset_id": rid, "new_dataset_id": nid}
    if target:
        body["target"] = target
    r = client.post("/api/analyses", json=body)
    return r.json().get("analysis", r.json())


# ------------------------------------------------------------------ formatting helpers
def test_text_helpers():
    assert clean("a < b & c → d") == "a &lt; b &amp; c -&gt; d"         # markup escaped, missing glyph replaced
    assert clean("χ² Δ") == "chi² delta "
    assert fmt(None) == "—" and fmt(True) == "Yes" and fmt(1234567) == "1,234,567"
    assert fmt(0.000012) == "1.20e-05" and fmt(12345.678) == "12,345.7" and fmt(float("nan")) == "—"
    assert fmt_p(1e-9) == "< 0.001" and fmt_p(0.0456) == "0.046" and fmt_p(None) == "—"


# ------------------------------------------------------------------ API: labelled classification analysis
def test_pdf_and_json_report_for_labelled_analysis(client, clf_model_bytes):
    ref, new = generate_dataset("classification", 400, 11), generate_dataset("classification", 400, 12)
    a = run_analysis(client, clf_model_bytes, ref, new, target="default")
    assert a["status"] == "completed"

    r = client.get(f"/api/analyses/{a['id']}/report", params={"format": "pdf"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == f'attachment; filename="driftguard_report_{a["id"][:8]}.pdf"'
    reader = PdfReader(io.BytesIO(r.content))
    assert len(reader.pages) >= 3 and reader.metadata.title.startswith("DriftGuard analysis report")
    text = pdf_text(r.content)
    for heading in SECTIONS:
        assert heading in text, heading
    report = client.get(f"/api/analyses/{a['id']}/report").json()
    # the PDF shows the same results as the JSON report
    assert report["section_3_data_drift"]["overall_status"] in text
    assert report["section_5_performance"]["status"] in text
    assert report["section_6_recommendation"]["status"] in text
    assert "Reference vs new performance" in text and "Confidence analysis" in text
    assert "No retraining has been performed" in text

    j = client.get(f"/api/analyses/{a['id']}/report", params={"download": True})
    assert j.headers["content-disposition"].endswith('.json"') and j.json()["analysis_id"] == a["id"]


def test_pdf_never_contains_internal_paths(client, clf_model_bytes):
    from app.core.config import get_settings
    ref = generate_dataset("classification", 300, 13)
    a = run_analysis(client, clf_model_bytes, ref, ref.copy(), target="default")
    text = pdf_text(client.get(f"/api/analyses/{a['id']}/report", params={"format": "pdf"}).content)
    settings = client.app.dependency_overrides.get(get_settings, get_settings)()
    for folder in (settings.storage_dir, settings.reports_dir):
        assert str(folder) not in text
    assert ".joblib" not in text.replace("(.joblib/pickle)", "")    # only the generic trust notice mentions it


# ------------------------------------------------------------------ API: prediction-only and invalid analyses
def test_prediction_only_report_states_performance_not_evaluated(client, reg_model_bytes):
    ref, new = generate_dataset("regression", 300, 14), generate_dataset("regression", 300, 15)
    a = run_analysis(client, reg_model_bytes, ref, new)           # no target: labels are not used
    text = pdf_text(client.get(f"/api/analyses/{a['id']}/report", params={"format": "pdf"}).content)
    assert "Not Evaluated" in text and "prediction-only analysis (no labels used)" in text
    assert "Labels are not used here" in text


def test_invalid_analysis_still_produces_a_report(client, clf_model_bytes):
    ref = generate_dataset("classification", 300, 16)
    a = run_analysis(client, clf_model_bytes, ref, ref.drop(columns=["age"]), target="default")
    assert a["status"] == "invalid"
    r = client.get(f"/api/analyses/{a['id']}/report", params={"format": "pdf"})
    assert r.status_code == 200
    text = pdf_text(r.content)
    assert "Validation issues" in text and "missing 1 column(s) the model needs: age" in text
    assert "Drift analysis is not available: the analysis did not complete (status: invalid)" in text
    for heading in SECTIONS:
        assert heading in text


def test_report_errors(client):
    assert client.get("/api/analyses/nope/report", params={"format": "pdf"}).status_code == 404
    assert client.get("/api/analyses/nope/report", params={"format": "xml"}).status_code in (400, 422)


# ------------------------------------------------------------------ prediction CSV
def test_prediction_csv_without_labels_has_no_label_columns(client, reg_model_bytes):
    ref, new = generate_dataset("regression", 300, 17), generate_dataset("regression", 250, 18)
    a = run_analysis(client, reg_model_bytes, ref, new)
    r = client.get(f"/api/analyses/{a['id']}/predictions")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert r.headers["content-disposition"].endswith(f'driftguard_predictions_{a["id"][:8]}.csv"')
    df = pd.read_csv(io.BytesIO(r.content))
    assert len(df) == 250 and "prediction" in df.columns
    assert "error" not in df.columns and "actual" not in df.columns


# ------------------------------------------------------------------ renderer robustness
def _minimal_report(**over):
    base = {"report_version": "1.0", "generated_at": "2026-12-03T10:00:00+00:00", "analysis_id": "abc12345xyz",
            "analysis_status": "completed",
            "section_1_model": {"name": "<b>model</b> & co", "task_type": "classification", "version_number": 1},
            "section_2_datasets": {"reference": {}, "new": {}, "target_column": None, "validation": None},
            "section_3_data_drift": None, "section_4_predictions": None, "section_5_performance": None,
            "section_6_recommendation": None, "section_7_retraining": {"performed": False},
            "section_8_limitations": []}
    base.update(over)
    return base


def test_renderer_handles_markup_and_missing_sections():
    text = pdf_text(render_pdf(_minimal_report()))
    assert "<b>model</b> & co" in text                       # shown literally, not interpreted as markup
    assert "Drift analysis is not available" in text and "None recorded." in text


@pytest.mark.parametrize("n_features", [1, 45])
def test_renderer_handles_few_and_many_features(n_features):
    feats = [{"feature": f"feature_number_{i}_with_a_long_name", "feature_type": "numeric", "test": "Kolmogorov-Smirnov",
              "statistic": 0.1, "p_value": 0.01, "adjusted_p_value": 0.02, "effect_size": 0.1, "psi": i / 10,
              "psi_band": "moderate", "status": "Inconclusive", "explanation": "x"} for i in range(n_features)]
    chart = {"type": "histogram", "bins": [{"label": str(b), "reference": 0.1, "new": 0.1} for b in range(10)]}
    drift = {"overall_status": "Possible Drift", "explanation": "e", "features_tested": n_features,
             "features_drifted": [], "feature_results": feats, "multivariate_check": {"performed": False},
             "visualizations": {"feature_scores": {"features": feats, "thresholds": {"psi_moderate": 0.1, "psi_major": 0.25}},
                                "distributions": {f["feature"]: chart for f in feats}},
             "configuration": {}}
    content = render_pdf(_minimal_report(section_3_data_drift=drift))
    assert content.startswith(b"%PDF") and "3. Data drift report" in pdf_text(content)
