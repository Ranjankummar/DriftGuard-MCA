"""
User-adjustable analysis settings (the Settings page), stored in the `app_settings` table.

Defaults come from the documented config classes. Every update is validated by actually
building the config objects, so invalid combinations (e.g. psi_moderate >= psi_major) are
rejected with a clear message instead of being saved.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.core.errors import ConfigError
from app.database.models import AppSetting
from app.ml.drift_detection import DriftConfig
from app.ml.performance_evaluation import PerformanceConfig
from app.ml.prediction_analysis import PredictionConfig
from app.ml.recommendation_engine import RecommendationPolicy
from app.services.analysis_service import AnalysisConfig

KEY = "analysis_defaults"

_D, _P, _PR, _R = DriftConfig(), PerformanceConfig(), PredictionConfig(), RecommendationPolicy()
DEFAULTS: dict[str, Any] = {
    # drift detection
    "alpha": _D.alpha, "correction": _D.correction, "psi_moderate": _D.psi_moderate, "psi_major": _D.psi_major,
    "min_samples": _D.min_samples, "dataset_drift_share": _D.dataset_drift_share,
    "multivariate_check": _D.multivariate_check, "multivariate_auc_threshold": _D.multivariate_auc_threshold,
    # persistence + recommendation policy
    "persistence_windows": _R.persistence_windows, "investigate_when_unlabelled": _R.investigate_when_unlabelled,
    "min_labelled_rows_for_retraining": _R.min_labelled_rows_for_retraining,
    "min_new_labelled_rows_for_retraining": _R.min_new_labelled_rows_for_retraining,
    # performance
    "classification_tolerance": _P.classification_tolerance, "regression_tolerance": _P.regression_tolerance,
    "min_labelled_rows": _P.min_labelled_rows,
    # predictions
    "low_confidence_threshold": _PR.low_confidence_threshold,
}
DRIFT_KEYS = ["alpha", "correction", "psi_moderate", "psi_major", "min_samples", "dataset_drift_share",
              "multivariate_check", "multivariate_auc_threshold", "persistence_windows"]
POLICY_KEYS = ["persistence_windows", "investigate_when_unlabelled", "min_labelled_rows_for_retraining",
               "min_new_labelled_rows_for_retraining"]
PERF_KEYS = ["classification_tolerance", "regression_tolerance", "min_labelled_rows"]
PRED_KEYS = ["low_confidence_threshold"]


def build_analysis_config(values: dict[str, Any]) -> AnalysisConfig:
    """Turn a flat settings dict into the analysis config objects (raises ConfigError if invalid)."""
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"Unknown setting(s): {sorted(unknown)}")
    v = {**DEFAULTS, **values}
    try:
        return AnalysisConfig(
            drift=DriftConfig(**{k: v[k] for k in DRIFT_KEYS}),
            performance=PerformanceConfig(**{k: v[k] for k in PERF_KEYS}),
            prediction=PredictionConfig(**{k: v[k] for k in PRED_KEYS}),
            policy=RecommendationPolicy(**{k: v[k] for k in POLICY_KEYS}),
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid settings: {exc}") from exc


def get_settings_values(db: Session) -> dict[str, Any]:
    row = db.get(AppSetting, KEY)
    return {**DEFAULTS, **(row.value if row else {})}


def update_settings_values(db: Session, patch: dict[str, Any]) -> dict[str, Any]:
    merged = {**get_settings_values(db), **patch}
    build_analysis_config(merged)                       # validate before saving
    row = db.get(AppSetting, KEY)
    changed = {k: v for k, v in merged.items() if DEFAULTS.get(k) != v}
    if row is None:
        db.add(AppSetting(key=KEY, value=changed))
    else:
        row.value = changed
    db.commit()
    return merged


def reset_settings(db: Session) -> dict[str, Any]:
    row = db.get(AppSetting, KEY)
    if row:
        db.delete(row)
        db.commit()
    return dict(DEFAULTS)
