"""
The comprehensive analysis report (JSON), in the eight sections of the project brief:

  1 Model information   2 Dataset information   3 Data drift   4 Predictions
  5 Performance         6 Recommendation        7 Retraining   8 Limitations

pdf_report.render_pdf renders this same structure as a PDF.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import Dataset, ModelVersionRow, RetrainingRecord
from app.ml.model_loader import TRUSTED_MODEL_NOTICE
from app.services.analysis_records import get_analysis, load_result
from app.services.model_service import get_model
from app.services.retraining_service import load_retraining_result


def _ds(ds: Dataset, section: dict | None) -> dict:
    return {"id": ds.id, "name": ds.name, "rows": ds.n_rows, "columns": ds.n_columns,
            "upload_validation_status": ds.validation_status,
            "analysis_validation_status": section.get("status") if section else None,
            "uploaded_at": ds.created_at.isoformat()}


def _version_status(db: Session, version_id: str | None) -> str | None:
    """Current lifecycle status of the candidate (candidate / active / archived / rejected)."""
    v = db.get(ModelVersionRow, version_id) if version_id else None
    return v.status if v else None


def build_report(db: Session, settings: Settings, analysis_id: str) -> dict[str, Any]:
    a = get_analysis(db, analysis_id)
    model = get_model(db, a.model_id)
    version = db.get(ModelVersionRow, a.model_version_id)
    result = load_result(settings, a) or {}
    sections = (result.get("validation") or {}).get("sections", {})
    drift, preds, perf, rec = (result.get(k) for k in ("drift", "predictions", "performance", "recommendation"))

    retr = db.scalars(select(RetrainingRecord).where(RetrainingRecord.analysis_id == a.id)
                      .order_by(RetrainingRecord.created_at.desc())).first()
    retr_result = load_retraining_result(settings, retr) if retr else None

    limitations: list[str] = [TRUSTED_MODEL_NOTICE]
    if a.status != "completed":
        limitations.append(f"The analysis did not complete (status: {a.status}). {a.error_message or ''}".strip())
    if drift:
        limitations.append("Detected data drift does not by itself prove that model accuracy has dropped.")
    if perf:
        limitations += perf.get("limitations", [])
    if preds:
        limitations += preds.get("limitations", [])
    if rec:
        # the recommendation repeats some caveats in its own words; keep one version of each
        covered = " ".join(limitations).lower()
        limitations += [r for r in rec.get("risks", []) if r not in limitations
                        and not ("baseline" in r.lower() and "baseline only if" in covered)]
    if drift and drift.get("n_insufficient"):
        limitations.append(f"{drift['n_insufficient']} feature(s) had insufficient data for statistical testing.")
    if retr_result:
        limitations += retr_result.get("limitations", [])
    limitations.append("Statistical thresholds (alpha, PSI bands, tolerances) are documented conventions and "
                       "can be changed in Settings; results depend on them.")

    return {
        "report_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "analysis_id": a.id,
        "analysis_status": a.status,
        "section_1_model": {
            "model_id": model.id, "name": model.name, "task_type": model.task_type,
            "version_number": version.version_number if version else None,
            "version_status": version.status if version else None,
            "estimator": version.estimator if version else None,
            "uploaded_at": version.created_at.isoformat() if version else None,
            "details": version.info if version else None,
        },
        "section_2_datasets": {
            "reference": _ds(db.get(Dataset, a.reference_dataset_id), sections.get("reference")),
            "new": _ds(db.get(Dataset, a.new_dataset_id), sections.get("new")),
            "target_column": a.target,
            "validation": result.get("validation"),
        },
        "section_3_data_drift": drift and {
            "overall_status": drift["status"], "explanation": drift["explanation"],
            "features_tested": drift["n_tested"], "features_drifted": drift["drifted_features"],
            "feature_results": [{k: f[k] for k in ("feature", "feature_type", "test", "statistic", "p_value",
                                                   "adjusted_p_value", "effect_size", "psi", "psi_band", "status",
                                                   "explanation")} for f in drift["features"]],
            "multivariate_check": drift["multivariate"],
            "visualizations": {"feature_scores": drift["chart"],
                               "distributions": {f["feature"]: f["chart"] for f in drift["features"]}},
            "configuration": drift["config"],
        },
        "section_4_predictions": preds and {
            "status": preds["status"], "explanation": preds["explanation"], "summary": preds["summary"],
            "tests": [{k: t[k] for k in ("feature", "test", "statistic", "adjusted_p_value", "psi", "status")}
                      for t in preds["tests"]],
            "anomalies": preds["anomalies"], "visualizations": preds["charts"],
        },
        "section_5_performance": perf and {
            "labels_available": perf["labels_available"], "status": perf["status"],
            "explanation": perf["explanation"], "primary_metric": perf["primary_metric"],
            "reference_metrics": (perf.get("reference") or {}).get("metrics"),
            "new_metrics": (perf.get("new") or {}).get("metrics"),
            "changes": perf["comparison"], "degradation_test": perf["degradation_test"],
            "indicators": perf["indicators"], "visualizations": perf["charts"],
        },
        "section_6_recommendation": rec and {k: rec[k] for k in ("status", "priority", "headline", "reasons",
                                                                 "evidence", "next_actions", "rules")},
        "section_7_retraining": {
            "performed": retr is not None,
            "status": retr.status if retr else None,
            "decision": retr.decision if retr else None,
            "candidate_version_id": retr.candidate_version_id if retr else None,
            "candidate_status": _version_status(db, retr.candidate_version_id) if retr else None,
            "chosen_algorithm": retr.chosen_algorithm if retr else None,
            "data_strategy": retr.data_strategy if retr else None,
            "training_seconds": retr.training_seconds if retr else None,
            "training_data": retr_result.get("data") if retr_result else None,
            "comparison": retr_result.get("comparison") if retr_result else None,
            "error": retr.error_message if retr else None,
            "note": "Replacement of the active model always requires explicit approval.",
        },
        "section_8_limitations": limitations,
    }
