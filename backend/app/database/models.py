"""
Database tables (SQLAlchemy ORM).

Design rule: the database stores METADATA and summaries; large content (model files,
CSV data, full analysis JSON with chart data, prediction CSVs) is stored as files in
controlled folders and referenced by a generated file name. This keeps the database
small and fast, and means a file can never be reached through a user-supplied path.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


def _id() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MLModel(Base):
    """A monitored model family (e.g. 'credit risk model'). Its files are versions."""
    __tablename__ = "models"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    task_type: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    versions: Mapped[list[ModelVersionRow]] = relationship(back_populates="model", cascade="all, delete-orphan",
                                                           order_by="ModelVersionRow.version_number")
    datasets: Mapped[list[Dataset]] = relationship(back_populates="model")
    analyses: Mapped[list[Analysis]] = relationship(back_populates="model")


class ModelVersionRow(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    version_number: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), index=True)       # active | candidate | archived | rejected
    source: Mapped[str] = mapped_column(String(20))                   # upload | retraining
    stored_name: Mapped[str] = mapped_column(String(64))              # file in storage/models
    original_filename: Mapped[str] = mapped_column(String(200))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    estimator: Mapped[str] = mapped_column(String(100))
    info: Mapped[dict] = mapped_column(JSON)                          # ModelInfo
    validation: Mapped[dict] = mapped_column(JSON)                    # model validation report
    parent_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    comparison_decision: Mapped[str | None] = mapped_column(String(40), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    override_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    model: Mapped[MLModel] = relationship(back_populates="versions")


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    kind: Mapped[str] = mapped_column(String(20), index=True)         # reference | new
    name: Mapped[str] = mapped_column(String(200))
    stored_name: Mapped[str] = mapped_column(String(64))
    original_filename: Mapped[str] = mapped_column(String(200))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    n_columns: Mapped[int] = mapped_column(Integer)
    columns: Mapped[list] = mapped_column(JSON)
    column_types: Mapped[dict] = mapped_column(JSON)
    validation_status: Mapped[str] = mapped_column(String(30))
    validation: Mapped[dict] = mapped_column(JSON)
    model_id: Mapped[str | None] = mapped_column(ForeignKey("models.id", ondelete="SET NULL"), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    model: Mapped[MLModel | None] = relationship(back_populates="datasets")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"))
    reference_dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    new_dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    target: Mapped[str | None] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(20), index=True)       # completed | invalid | failed
    drift_status: Mapped[str | None] = mapped_column(String(40), nullable=True)
    n_features_drifted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_features_tested: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prediction_status: Mapped[str | None] = mapped_column(String(40), nullable=True)
    performance_status: Mapped[str | None] = mapped_column(String(40), nullable=True)
    labels_available: Mapped[bool] = mapped_column(Boolean, default=False)
    recommendation: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    priority: Mapped[str | None] = mapped_column(String(10), nullable=True)
    config: Mapped[dict] = mapped_column(JSON)
    validation: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    result_file: Mapped[str | None] = mapped_column(String(100), nullable=True)       # reports/analyses/<id>/...
    predictions_file: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    model: Mapped[MLModel] = relationship(back_populates="analyses")
    drift_results: Mapped[list[DriftResultRow]] = relationship(cascade="all, delete-orphan")
    performance_results: Mapped[list[PerformanceResultRow]] = relationship(cascade="all, delete-orphan")


class DriftResultRow(Base):
    __tablename__ = "drift_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    feature: Mapped[str] = mapped_column(String(200))
    feature_type: Mapped[str] = mapped_column(String(20))
    test: Mapped[str] = mapped_column(String(40))
    statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    adjusted_p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    psi: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(40))


class PerformanceResultRow(Base):
    __tablename__ = "performance_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    metric: Mapped[str] = mapped_column(String(40))
    reference_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    relative_change: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False)


class RetrainingRecord(Base):
    __tablename__ = "retraining_records"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    existing_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"))
    candidate_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(20))                   # completed | failed
    decision: Mapped[str | None] = mapped_column(String(40), nullable=True)
    chosen_algorithm: Mapped[str | None] = mapped_column(String(120), nullable=True)
    data_strategy: Mapped[str | None] = mapped_column(String(20), nullable=True)
    primary_metric: Mapped[str | None] = mapped_column(String(20), nullable=True)
    existing_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    candidate_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    training_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    config: Mapped[dict] = mapped_column(JSON)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_file: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20))                   # running | completed | failed
    config: Mapped[dict] = mapped_column(JSON)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    result_file: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    action: Mapped[str] = mapped_column(String(40))
    actor: Mapped[str | None] = mapped_column(String(100), nullable=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AppSetting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(50), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
