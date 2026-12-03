"""Model endpoints: upload, list, detail, versions, approval workflow, reference association."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.database import get_db
from app.database.models import MLModel
from app.schemas.model_schema import (
    ApproveRequest, AssociateReferenceRequest, AuditEntryOut, ModelDetail, ModelSummary, ModelUploadResponse,
    ModelVersionOut, ReferenceDatasetRef, RejectRequest, RollbackRequest,
)
from app.services import model_service as svc

router = APIRouter(prefix="/api/models", tags=["Models"])


def to_summary(m: MLModel) -> ModelSummary:
    active = next((v for v in m.versions if v.status == "active"), None)
    return ModelSummary(id=m.id, name=m.name, description=m.description, task_type=m.task_type,
                        created_at=m.created_at,
                        active_version=ModelVersionOut.model_validate(active) if active else None,
                        version_count=len(m.versions), analysis_count=len(m.analyses))


def to_detail(db: Session, m: MLModel) -> ModelDetail:
    s = to_summary(m)
    active = next((v for v in m.versions if v.status == "active"), None)
    return ModelDetail(
        **s.model_dump(), info=active.info if active else None, validation=active.validation if active else None,
        versions=[ModelVersionOut.model_validate(v) for v in m.versions],
        reference_datasets=[ReferenceDatasetRef.model_validate(d) for d in m.datasets if d.kind == "reference"],
        audit_log=[AuditEntryOut.model_validate(a) for a in svc.audit_entries(db, m.id)],
        security_notice=svc.trusted_notice())


@router.post("/upload", response_model=ModelUploadResponse, status_code=status.HTTP_201_CREATED,
             summary="Upload a trusted scikit-learn model (.joblib)",
             description="Only upload model files from a trusted source: joblib/pickle files can execute code "
                         "when loaded. Pass `model_id` to add the file as a new CANDIDATE version of an existing "
                         "model (approval required).")
def upload_model(file: UploadFile = File(...), name: str | None = Form(None), description: str | None = Form(None),
                 reference_dataset_id: str | None = Form(None), model_id: str | None = Form(None),
                 db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    model, version = svc.upload_model(db, settings, file.file, file.filename or "model.joblib", name, description,
                                      reference_dataset_id or None, model_id or None)
    msg = ("Model uploaded and set as the active version." if version.status == "active"
           else "File added as a candidate version; it becomes active only after explicit approval.")
    return ModelUploadResponse(model=to_detail(db, model), version=ModelVersionOut.model_validate(version), message=msg)


@router.get("", response_model=list[ModelSummary], summary="List monitored models")
def list_models(db: Session = Depends(get_db)):
    return [to_summary(m) for m in svc.list_models(db)]


@router.get("/{model_id}", response_model=ModelDetail, summary="Model details, version history and audit log")
def get_model(model_id: str, db: Session = Depends(get_db)):
    return to_detail(db, svc.get_model(db, model_id))


@router.put("/{model_id}/reference-dataset", response_model=ModelDetail,
            summary="Associate a reference dataset with the model")
def associate_reference(model_id: str, body: AssociateReferenceRequest, db: Session = Depends(get_db)):
    svc.associate_reference(db, model_id, body.dataset_id)
    return to_detail(db, svc.get_model(db, model_id))


@router.post("/{model_id}/versions/{version_id}/approve", response_model=ModelDetail,
             summary="Approve a candidate version (replaces the active model; requires confirm=true)")
def approve(model_id: str, version_id: str, body: ApproveRequest, db: Session = Depends(get_db)):
    return to_detail(db, svc.approve_version(db, model_id, version_id, body.approver, body.confirm,
                                             body.override_reason))


@router.post("/{model_id}/versions/{version_id}/reject", response_model=ModelDetail,
             summary="Reject a candidate version")
def reject(model_id: str, version_id: str, body: RejectRequest, db: Session = Depends(get_db)):
    return to_detail(db, svc.reject_version(db, model_id, version_id, body.actor, body.reason))


@router.post("/{model_id}/versions/{version_id}/rollback", response_model=ModelDetail,
             summary="Re-activate an archived version")
def rollback(model_id: str, version_id: str, body: RollbackRequest, db: Session = Depends(get_db)):
    return to_detail(db, svc.rollback_version(db, model_id, version_id, body.actor, body.reason))
