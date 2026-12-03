"""
Running an analysis from stored model/dataset records and saving the outcome.

Saved per analysis:
  database : summary row (statuses, recommendation, timings) + one row per feature drift
             result + one row per performance metric — queryable for history and dashboard
  files    : reports/analyses/<id>/analysis.json  (full result incl. chart data)
             reports/analyses/<id>/predictions.csv
Invalid inputs are saved too (status "invalid", with the validation report), so the history
shows every attempt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.database.models import Analysis, DriftResultRow, PerformanceResultRow
from app.ml.prediction_analysis import PredictionError
from app.services.analysis_service import run_analysis
from app.services.dataset_service import get_dataset, load_dataframe
from app.services.model_service import active_version, get_model, get_version, load_version
from app.services.settings_service import build_analysis_config, get_settings_values
from app.utils.file_utils import safe_join
from app.utils.logging_utils import get_logger

logger = get_logger("driftguard.analysis")
DRIFT_FLAG = ("Dataset Drift", "Partial Drift")


def analysis_folder(settings: Settings, analysis_id: str) -> Path:
    return safe_join(settings.analyses_dir, analysis_id)


def drift_history(db: Session, model_id: str, limit: int = 20) -> list[bool]:
    """Dataset-level drift flags of earlier completed analyses of this model, oldest first."""
    rows = db.scalars(select(Analysis.drift_status).where(Analysis.model_id == model_id,
                                                          Analysis.status == "completed")
                      .order_by(Analysis.created_at.desc()).limit(limit))
    return [s in DRIFT_FLAG for s in reversed(list(rows))]


def create_analysis(db: Session, settings: Settings, model_id: str, reference_dataset_id: str,
                    new_dataset_id: str, target: str | None = None, overrides: dict[str, Any] | None = None,
                    model_version_id: str | None = None) -> Analysis:
    model = get_model(db, model_id)
    version = get_version(db, model, model_version_id) if model_version_id else active_version(model)
    ref_ds, new_ds = get_dataset(db, reference_dataset_id), get_dataset(db, new_dataset_id)
    if ref_ds.kind != "reference":
        raise ConflictError("The selected reference dataset was uploaded as a 'new' dataset.", "wrong_dataset_kind")
    if new_ds.kind != "new":
        raise ConflictError("The selected new dataset was uploaded as a 'reference' dataset.", "wrong_dataset_kind")

    values = {**get_settings_values(db), **(overrides or {})}
    cfg = build_analysis_config(values)
    history = drift_history(db, model.id)

    row = Analysis(model_id=model.id, model_version_id=version.id, reference_dataset_id=ref_ds.id,
                   new_dataset_id=new_ds.id, target=target or None, status="running", config=values)
    db.add(row)
    db.flush()

    t0 = time.perf_counter()
    try:
        mdl, info = load_version(settings, version)
        out = run_analysis(mdl, info, load_dataframe(settings, ref_ds), load_dataframe(settings, new_ds),
                           target or None, cfg, history)
    except PredictionError as exc:
        row.status, row.error_message = "failed", str(exc)
        row.duration_seconds = round(time.perf_counter() - t0, 3)
        db.commit()
        return row
    except Exception:
        logger.exception("Analysis %s failed", row.id)
        row.status, row.error_message = "failed", "The analysis failed unexpectedly. See server logs."
        row.duration_seconds = round(time.perf_counter() - t0, 3)
        db.commit()
        return row

    row.duration_seconds = round(time.perf_counter() - t0, 3)
    row.validation = out.validation.to_dict()
    folder = analysis_folder(settings, row.id)
    folder.mkdir(parents=True, exist_ok=True)
    payload = out.to_dict()
    payload["analysis_id"] = row.id
    (folder / "analysis.json").write_text(json.dumps(payload, default=str), encoding="utf-8")
    row.result_file = f"{row.id}/analysis.json"

    if not out.validation.is_valid:
        row.status = "invalid"
        row.error_message = "Inputs failed validation; see the validation report."
        db.commit()
        return row

    out.prediction_table.to_csv(folder / "predictions.csv", index=False)
    row.predictions_file = f"{row.id}/predictions.csv"
    d, p, f, r = out.drift, out.predictions, out.performance, out.recommendation
    row.status = "completed"
    row.drift_status, row.n_features_drifted, row.n_features_tested = d.status, d.n_drifted, d.n_tested
    row.prediction_status, row.performance_status = p.status, f.status
    row.labels_available = bool(f.labels_available)
    row.recommendation, row.priority = r.status, r.priority
    for fr in d.features:
        db.add(DriftResultRow(analysis_id=row.id, feature=fr.feature, feature_type=fr.feature_type, test=fr.test,
                              statistic=fr.statistic, p_value=fr.p_value, adjusted_p_value=fr.adjusted_p_value,
                              psi=fr.psi, status=fr.status))
    for c in f.comparison:
        db.add(PerformanceResultRow(analysis_id=row.id, metric=c["metric"], reference_value=c["reference"],
                                    new_value=c["new"], relative_change=c["relative_change"], is_primary=c["primary"]))
    db.commit()
    return row


def get_analysis(db: Session, analysis_id: str) -> Analysis:
    a = db.get(Analysis, analysis_id)
    if a is None:
        raise NotFoundError("Analysis", analysis_id)
    return a


def load_result(settings: Settings, analysis: Analysis) -> dict | None:
    if not analysis.result_file:
        return None
    path = safe_join(settings.analyses_dir, analysis.result_file)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def predictions_path(settings: Settings, analysis: Analysis) -> Path:
    if not analysis.predictions_file:
        raise ConflictError("This analysis has no predictions (it did not complete).", "no_predictions")
    path = safe_join(settings.analyses_dir, analysis.predictions_file)
    if not path.exists():
        raise NotFoundError("Predictions file for analysis", analysis.id)
    return path


def list_analyses(db: Session, model_id: str | None = None, status: str | None = None,
                  limit: int = 50, offset: int = 0) -> tuple[list[Analysis], int]:
    q = select(Analysis)
    if model_id:
        q = q.where(Analysis.model_id == model_id)
    if status:
        q = q.where(Analysis.status == status)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.order_by(Analysis.created_at.desc()).limit(limit).offset(offset))
    return list(rows), int(total or 0)
