"""
End-to-end analysis pipeline (no database yet — persistence is added in Phase 8).

    validate inputs -> input drift -> predictions -> prediction analysis -> performance -> recommendation

Rules enforced here:
  * nothing runs on invalid inputs (validation errors stop the pipeline)
  * labels are never given to the model: predictions use feature columns only;
    the target is used solely to score predictions afterwards
  * performance is only computed when the user selected a target that exists
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.ml.data_validation import InputValidationResult, ValidationConfig, validate_analysis_inputs
from app.ml.drift_detection import DatasetDriftResult, DriftConfig, detect_drift
from app.ml.model_loader import ModelInfo
from app.ml.performance_evaluation import PerformanceConfig, PerformanceResult, evaluate_performance
from app.ml.recommendation_engine import Recommendation, RecommendationPolicy, recommend
from app.ml.prediction_analysis import (
    PredictionAnalysisResult, PredictionConfig, analyze_predictions, build_prediction_table, generate_predictions,
)


@dataclass
class AnalysisConfig:
    drift: DriftConfig = field(default_factory=DriftConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    policy: RecommendationPolicy = field(default_factory=RecommendationPolicy)


@dataclass
class AnalysisOutcome:
    validation: InputValidationResult
    model_info: ModelInfo
    drift: DatasetDriftResult | None = None
    predictions: PredictionAnalysisResult | None = None
    performance: PerformanceResult | None = None
    recommendation: Recommendation | None = None
    prediction_table: pd.DataFrame | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def completed(self) -> bool:
        return self.validation.is_valid and self.recommendation is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed": self.completed,
            "model": self.model_info.to_dict(),
            "validation": self.validation.to_dict(),
            "drift": self.drift.to_dict() if self.drift else None,
            "predictions": self.predictions.to_dict() if self.predictions else None,
            "performance": self.performance.to_dict() if self.performance else None,
            "recommendation": self.recommendation.to_dict() if self.recommendation else None,
            "timings_seconds": self.timings,
        }


def run_analysis(model: Any, info: ModelInfo, reference: pd.DataFrame, new: pd.DataFrame,
                 target: str | None = None, config: AnalysisConfig | None = None,
                 drift_history: list[bool] | None = None) -> AnalysisOutcome:
    """drift_history: dataset-level drift flags of earlier analyses of this model, oldest first."""
    cfg = config or AnalysisConfig()
    t = time.perf_counter
    t0 = t()
    validation = validate_analysis_inputs(model, info, reference, new, target, cfg.validation)
    out = AnalysisOutcome(validation, info)
    out.timings["validation"] = round(t() - t0, 3)
    if not validation.is_valid:
        return out

    features = validation.features
    t0 = t()
    out.drift = detect_drift(reference, new, features, validation.feature_types, cfg.drift)
    out.timings["drift"] = round(t() - t0, 3)

    t0 = t()
    ref_pred = generate_predictions(model, info, reference, features)     # features only, never the target
    new_pred = generate_predictions(model, info, new, features)
    out.predictions = analyze_predictions(info, ref_pred, new_pred, cfg.drift, cfg.prediction)
    out.prediction_table = build_prediction_table(new, new_pred, info.task_type, target)
    out.timings["predictions"] = round(t() - t0, 3)

    t0 = t()
    out.performance = evaluate_performance(info.task_type, info.classes, reference, new, target,
                                           ref_pred, new_pred, cfg.performance)
    out.timings["performance"] = round(t() - t0, 3)

    ref_labelled = int(reference[target].notna().sum()) if target and target in reference.columns else 0
    out.recommendation = recommend(out.drift, out.predictions, out.performance, validation,
                                   ref_labelled, drift_history, cfg.policy)
    return out
