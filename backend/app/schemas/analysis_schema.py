"""Analysis, retraining, dashboard, settings and experiment API shapes."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalysisCreate(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    reference_dataset_id: str
    new_dataset_id: str
    target: str | None = Field(default=None, description="Label column in the new dataset, if labels exist.")
    model_version_id: str | None = Field(default=None, description="Defaults to the active version.")
    settings: dict[str, Any] = Field(default_factory=dict,
                                     description="Per-analysis overrides of Settings (e.g. alpha, psi_moderate).")


class AnalysisSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    id: str
    model_id: str
    model_name: str | None = None
    model_version_id: str
    reference_dataset_id: str
    new_dataset_id: str
    target: str | None
    status: str
    drift_status: str | None
    n_features_drifted: int | None
    n_features_tested: int | None
    prediction_status: str | None
    performance_status: str | None
    labels_available: bool
    recommendation: str | None
    priority: str | None
    error_message: str | None
    duration_seconds: float | None
    created_at: datetime


class AnalysisDetail(AnalysisSummary):
    config: dict[str, Any]
    result: dict[str, Any] | None = None


class AnalysisList(BaseModel):
    total: int
    items: list[AnalysisSummary]


class RetrainRequest(BaseModel):
    split_method: Literal["random", "chronological"] = "random"
    time_column: str | None = None
    data_strategies: list[Literal["new_only", "combined"]] = Field(default_factory=lambda: ["new_only", "combined"])
    min_relative_improvement: float | None = None
    max_secondary_worsening: float | None = None

    def options(self) -> dict[str, Any]:
        o: dict[str, Any] = {"split_method": self.split_method, "time_column": self.time_column,
                             "data_strategies": tuple(self.data_strategies)}
        for k in ("min_relative_improvement", "max_secondary_worsening"):
            if getattr(self, k) is not None:
                o[k] = getattr(self, k)
        return o


class RetrainingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    analysis_id: str
    model_id: str
    existing_version_id: str
    candidate_version_id: str | None
    status: str
    decision: str | None
    chosen_algorithm: str | None
    data_strategy: str | None
    primary_metric: str | None
    existing_value: float | None
    candidate_value: float | None
    training_seconds: float | None
    error_message: str | None
    created_at: datetime
    result: dict[str, Any] | None = None


class DashboardSummary(BaseModel):
    total_models: int
    total_analyses: int
    completed_analyses: int
    drift_alerts: int
    retraining_recommendations: int
    investigate_recommendations: int
    pending_candidates: int
    recommendation_counts: dict[str, int]
    recent_analyses: list[AnalysisSummary]


class SettingsOut(BaseModel):
    values: dict[str, Any]
    defaults: dict[str, Any]


class SettingsUpdate(BaseModel):
    values: dict[str, Any]


class ExperimentRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    status: str
    config: dict[str, Any]
    summary: dict[str, Any] | None
    error_message: str | None
    duration_seconds: float | None
    created_at: datetime
