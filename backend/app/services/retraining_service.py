"""
Retraining from a stored analysis: train a candidate, compare, save it as a CANDIDATE version.
The active model is never changed here — that only happens through the approval endpoint.
"""
from __future__ import annotations

import io
import json
from typing import Any

import joblib
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConfigError, ConflictError, NotFoundError
from app.database.models import ModelVersionRow, RetrainingRecord
from app.ml.data_validation import validate_analysis_inputs
from app.ml.model_comparison import ComparisonConfig
from app.ml.model_loader import inspect_model
from app.ml.retraining import RetrainingConfig, RetrainingError, train_candidate
from app.services.analysis_records import get_analysis
from app.services.dataset_service import get_dataset, load_dataframe
from app.services.model_service import active_version, get_model, load_version, register_retrained_candidate
from app.utils.file_utils import ALLOWED_MODEL_EXTENSIONS, safe_join, save_upload


def retrain_from_analysis(db: Session, settings: Settings, analysis_id: str,
                          options: dict[str, Any] | None = None) -> RetrainingRecord:
    a = get_analysis(db, analysis_id)
    if a.status != "completed":
        raise ConflictError("Retraining needs a completed analysis.", "analysis_not_completed")
    if not a.target or not a.labels_available:
        raise ConflictError("Retraining needs actual labels: run the analysis with a target column whose values "
                            "are present in the new dataset.", "labels_required")
    model = get_model(db, a.model_id)
    existing = db.get(ModelVersionRow, a.model_version_id)
    if existing is None or existing.id != active_version(model).id:
        raise ConflictError("This analysis used a model version that is no longer active. Run a new analysis "
                            "with the active model first.", "stale_analysis")

    opts = dict(options or {})
    try:
        comp = ComparisonConfig(**{k: opts.pop(k) for k in list(opts)
                                   if k in ("min_relative_improvement", "max_secondary_worsening")})
        cfg = RetrainingConfig(comparison=comp, **opts)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid retraining options: {exc}") from exc

    ref = load_dataframe(settings, get_dataset(db, a.reference_dataset_id))
    new = load_dataframe(settings, get_dataset(db, a.new_dataset_id))
    current, info = load_version(settings, existing)
    v = validate_analysis_inputs(current, info, ref, new, a.target)
    if not v.is_valid:
        raise ConflictError("The analysis inputs are no longer valid.", "invalid_inputs")

    record = RetrainingRecord(analysis_id=a.id, model_id=model.id, existing_version_id=existing.id,
                              status="running", config={**(options or {})})
    db.add(record)
    db.flush()
    try:
        result = train_candidate(current, info, ref, new, v.features, v.feature_types, a.target, cfg, model.name)
    except RetrainingError as exc:
        record.status, record.error_message = "failed", str(exc)
        db.commit()
        raise

    # save the candidate file through the same safe-storage path as uploads
    buf = io.BytesIO()
    joblib.dump(result.model, buf, compress=3)
    buf.seek(0)
    stored = save_upload(buf, f"{model.name}_candidate.joblib", settings.models_dir, ALLOWED_MODEL_EXTENSIONS,
                         settings.max_model_size_mb)
    cand_info, cand_report = inspect_model(result.model)
    version = ModelVersionRow(
        model_id=model.id, version_number=0, status="pending", source="retraining", stored_name=stored.stored_name,
        original_filename=stored.original_name, size_bytes=stored.size_bytes, sha256=stored.sha256,
        estimator=cand_info.final_estimator, info=cand_info.to_dict(), validation=cand_report.to_dict(),
        notes=f"{result.chosen_algorithm}; {result.chosen_data_strategy}")
    db.add(version)
    db.flush()
    register_retrained_candidate(db, model, version, result.comparison.decision)

    c = result.comparison
    primary = next(m for m in c.metric_changes if m["primary"])
    path = safe_join(settings.retraining_dir, f"{record.id}.json")
    payload = result.to_dict()
    payload.update(retraining_id=record.id, candidate_version_id=version.id, existing_version_id=existing.id)
    path.write_text(json.dumps(payload, default=str), encoding="utf-8")

    record.candidate_version_id = version.id
    record.status, record.decision = "completed", c.decision
    record.chosen_algorithm, record.data_strategy = result.chosen_algorithm, result.chosen_data_strategy
    record.primary_metric, record.existing_value, record.candidate_value = c.primary_metric, primary["existing"], primary["candidate"]
    record.training_seconds, record.result_file = result.training_seconds, path.name
    db.commit()
    return record


def load_retraining_result(settings: Settings, record: RetrainingRecord) -> dict | None:
    if not record.result_file:
        return None
    path = safe_join(settings.retraining_dir, record.result_file)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def list_retraining(db: Session, model_id: str) -> list[RetrainingRecord]:
    get_model(db, model_id)
    return list(db.scalars(select(RetrainingRecord).where(RetrainingRecord.model_id == model_id)
                           .order_by(RetrainingRecord.created_at.desc())))


def get_retraining(db: Session, retraining_id: str) -> RetrainingRecord:
    r = db.get(RetrainingRecord, retraining_id)
    if r is None:
        raise NotFoundError("Retraining record", retraining_id)
    return r
