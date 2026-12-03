"""Model and model-version API shapes."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    id: str
    version_number: int
    status: str
    source: str
    original_filename: str
    size_bytes: int
    estimator: str
    parent_version_id: str | None
    comparison_decision: str | None
    approved_at: datetime | None
    approved_by: str | None
    override_reason: str | None
    notes: str | None
    created_at: datetime


class ModelSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    description: str | None
    task_type: str
    created_at: datetime
    active_version: ModelVersionOut | None = None
    version_count: int = 0
    analysis_count: int = 0


class ReferenceDatasetRef(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    n_rows: int
    created_at: datetime


class AuditEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    action: str
    version_id: str | None
    actor: str | None
    details: dict[str, Any]
    created_at: datetime


class ModelDetail(ModelSummary):
    info: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    versions: list[ModelVersionOut] = []
    reference_datasets: list[ReferenceDatasetRef] = []
    audit_log: list[AuditEntryOut] = []
    security_notice: str


class ModelUploadResponse(BaseModel):
    model: ModelDetail
    version: ModelVersionOut
    message: str


class ApproveRequest(BaseModel):
    approver: str = Field(min_length=1, max_length=100)
    confirm: bool = Field(description="Must be true: explicit confirmation that the active model will be replaced.")
    override_reason: str | None = Field(default=None, max_length=1000)


class RejectRequest(BaseModel):
    actor: str = Field(min_length=1, max_length=100)
    reason: str | None = Field(default=None, max_length=1000)


class RollbackRequest(BaseModel):
    actor: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=1000)


class AssociateReferenceRequest(BaseModel):
    dataset_id: str
