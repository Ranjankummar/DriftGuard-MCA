"""
Model upload, inspection, version history and the approval workflow (persisted).

The state rules come from `app.ml.model_lifecycle` — this module loads the versions
from the database into a ModelRegistry, applies the requested action there (so the
exact same, tested rules apply), then writes the changes and audit entries back.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.database.models import AuditLog, Dataset, MLModel, ModelVersionRow
from app.ml.model_lifecycle import ACTIVE, CANDIDATE, ModelRegistry, ModelVersion
from app.ml.model_loader import TRUSTED_MODEL_NOTICE, ModelInfo, load_and_inspect
from app.ml.validation_report import ValidationFailed
from app.utils.file_utils import ALLOWED_MODEL_EXTENSIONS, delete_stored_file, safe_join, save_upload


# ------------------------------------------------------------------ lookups
def get_model(db: Session, model_id: str) -> MLModel:
    m = db.get(MLModel, model_id)
    if m is None:
        raise NotFoundError("Model", model_id)
    return m


def get_version(db: Session, model: MLModel, version_id: str) -> ModelVersionRow:
    for v in model.versions:
        if v.id == version_id:
            return v
    raise NotFoundError("Model version", version_id)


def active_version(model: MLModel) -> ModelVersionRow:
    for v in model.versions:
        if v.status == ACTIVE:
            return v
    raise ConflictError("This model has no active version.", "no_active_version")


def version_path(settings: Settings, version: ModelVersionRow) -> Path:
    return safe_join(settings.models_dir, version.stored_name)


def load_version(settings: Settings, version: ModelVersionRow) -> tuple[Any, ModelInfo]:
    model, info, report = load_and_inspect(version_path(settings, version))
    if info is None:
        raise ConflictError("The stored model file is no longer usable.", "model_unusable")
    return model, info


# ------------------------------------------------------------------ upload
def upload_model(db: Session, settings: Settings, stream: BinaryIO, filename: str, name: str | None,
                 description: str | None = None, reference_dataset_id: str | None = None,
                 model_id: str | None = None) -> tuple[MLModel, ModelVersionRow]:
    """
    New model (model_id=None): the file becomes version 1, ACTIVE.
    Existing model: the file becomes a CANDIDATE version (approval needed; with no
    comparison, approval requires a written override reason).
    """
    existing = get_model(db, model_id) if model_id else None
    stored = save_upload(stream, filename, settings.models_dir, ALLOWED_MODEL_EXTENSIONS, settings.max_model_size_mb)
    try:
        _, info, report = load_and_inspect(stored.path)
    except ValidationFailed:
        delete_stored_file(settings.models_dir, stored.stored_name)
        raise
    if info is None:
        delete_stored_file(settings.models_dir, stored.stored_name)
        exc = ValidationFailed(report.errors[0].code, report.errors[0].message)
        exc.report = report.to_dict()
        raise exc
    if existing is not None and existing.task_type != info.task_type:
        delete_stored_file(settings.models_dir, stored.stored_name)
        raise ConflictError(f"This model is a {existing.task_type} model; the uploaded file is a "
                            f"{info.task_type} model.", "task_type_mismatch")

    if existing is None:
        model = MLModel(name=(name or Path(stored.original_name).stem)[:200], description=description,
                        task_type=info.task_type)
        db.add(model)
        db.flush()
    else:
        model = existing

    version = ModelVersionRow(
        model_id=model.id, version_number=0, status="pending", source="upload", stored_name=stored.stored_name,
        original_filename=stored.original_name, size_bytes=stored.size_bytes, sha256=stored.sha256,
        estimator=info.final_estimator, info=info.to_dict(), validation=report.to_dict())
    db.add(version)
    db.flush()

    reg, n_log = _registry(model)
    if existing is None:
        mv = reg.register_initial(version.id, notes="uploaded")
    else:
        mv = reg.register_candidate(version.id, comparison_decision=None, notes="uploaded manually; no comparison")
    version.version_number, version.status = mv.version_number, mv.status
    version.parent_version_id, version.approved_by = mv.parent_version_id, mv.approved_by
    if mv.approved_at:
        version.approved_at = datetime.fromisoformat(mv.approved_at)
    _write_audit(db, model, reg, n_log)

    if reference_dataset_id:
        ds = db.get(Dataset, reference_dataset_id)
        if ds is None or ds.kind != "reference":
            raise NotFoundError("Reference dataset", reference_dataset_id)
        ds.model_id = model.id
    db.commit()
    db.refresh(model)
    return model, version


def associate_reference(db: Session, model_id: str, dataset_id: str) -> Dataset:
    model = get_model(db, model_id)
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise NotFoundError("Dataset", dataset_id)
    if ds.kind != "reference":
        raise ConflictError("Only reference datasets can be associated with a model.", "wrong_dataset_kind")
    ds.model_id = model.id
    db.commit()
    return ds


def list_models(db: Session) -> list[MLModel]:
    return list(db.scalars(select(MLModel).order_by(MLModel.created_at.desc())))


def audit_entries(db: Session, model_id: str) -> list[AuditLog]:
    return list(db.scalars(select(AuditLog).where(AuditLog.model_id == model_id).order_by(AuditLog.id)))


# ------------------------------------------------------------------ lifecycle (rules from model_lifecycle)
def _registry(model: MLModel) -> tuple[ModelRegistry, int]:
    reg = ModelRegistry(model.name)
    for v in model.versions:
        if v.status == "pending":
            continue
        reg.versions.append(ModelVersion(
            version_id=v.id, model_name=model.name, version_number=v.version_number, status=v.status,
            parent_version_id=v.parent_version_id, comparison_decision=v.comparison_decision,
            approved_by=v.approved_by, override_reason=v.override_reason, notes=v.notes))
    return reg, 0


def _write_audit(db: Session, model: MLModel, reg: ModelRegistry, start: int) -> None:
    for e in reg.audit_log[start:]:
        details = {k: v for k, v in e.items() if k not in ("time", "action", "version_id", "actor")}
        db.add(AuditLog(model_id=model.id, version_id=e["version_id"], action=e["action"], actor=e["actor"],
                        details=details))


def _apply(db: Session, model: MLModel, reg: ModelRegistry, n_log: int) -> None:
    rows = {v.id: v for v in model.versions}
    for mv in reg.versions:
        row = rows[mv.version_id]
        row.status = mv.status
        row.approved_by = mv.approved_by
        row.override_reason = mv.override_reason
        row.notes = mv.notes
        if mv.approved_at:
            row.approved_at = datetime.fromisoformat(mv.approved_at)
    _write_audit(db, model, reg, n_log)
    db.commit()


def register_retrained_candidate(db: Session, model: MLModel, version: ModelVersionRow, decision: str) -> None:
    reg, n = _registry(model)
    mv = reg.register_candidate(version.id, comparison_decision=decision, notes="created by retraining")
    version.version_number, version.status = mv.version_number, CANDIDATE
    version.parent_version_id, version.comparison_decision = mv.parent_version_id, decision
    _write_audit(db, model, reg, n)


def approve_version(db: Session, model_id: str, version_id: str, approver: str, confirm: bool,
                    override_reason: str | None) -> MLModel:
    model = get_model(db, model_id)
    get_version(db, model, version_id)
    reg, n = _registry(model)
    reg.approve(version_id, approver, confirm=confirm, override_reason=override_reason)
    _apply(db, model, reg, n)
    return model


def reject_version(db: Session, model_id: str, version_id: str, actor: str, reason: str | None) -> MLModel:
    model = get_model(db, model_id)
    get_version(db, model, version_id)
    reg, n = _registry(model)
    reg.reject(version_id, actor, reason)
    _apply(db, model, reg, n)
    return model


def rollback_version(db: Session, model_id: str, version_id: str, actor: str, reason: str) -> MLModel:
    model = get_model(db, model_id)
    get_version(db, model, version_id)
    reg, n = _registry(model)
    reg.rollback(version_id, actor, reason)
    _apply(db, model, reg, n)
    return model


def trusted_notice() -> str:
    return TRUSTED_MODEL_NOTICE
