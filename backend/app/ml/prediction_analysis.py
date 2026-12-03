"""
Prediction analysis: what is the model predicting now, and how does that compare
with what it predicted on the reference data?

This needs NO labels. It looks only at the model's outputs:
    classification : predicted class shares, confidence (max probability) if available
    regression     : predicted value distribution

The same statistical machinery as input drift (Phase 4) is reused, so prediction
shifts get the same KS/Chi-square + PSI + Holm treatment and the same statuses.

Important limitation (stated in every result): a change in predictions does NOT prove
the model has become worse. Predictions SHOULD change when the inputs change
legitimately (e.g. riskier applicants -> more predicted defaults). Only labels can
confirm degradation (performance_evaluation.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from app.ml.drift_detection import DRIFT, INCONCLUSIVE, DriftConfig, detect_drift
from app.ml.model_loader import ModelInfo
from app.ml.preprocessing import prepare_features

PRED_COL = "prediction"
CONF_COL = "confidence"
PROBA_PREFIX = "probability_"


@dataclass(frozen=True)
class PredictionConfig:
    # A classification prediction with max probability below this is "low confidence".
    # 0.6 is a readable default for binary problems; for many classes a lower value
    # may be appropriate (uniform guessing = 1 / n_classes).
    low_confidence_threshold: float = 0.6
    # Regression: new predictions beyond the reference predictions' 1st–99th percentiles.
    # About 2 % is expected by construction; much more suggests extrapolation.
    extreme_quantiles: tuple[float, float] = (0.01, 0.99)
    # Flag an anomaly when a rate exceeds its reference level by this many percentage points.
    anomaly_margin: float = 0.05

    def __post_init__(self):
        if not 0 < self.low_confidence_threshold < 1:
            raise ValueError("low_confidence_threshold must be in (0, 1)")
        lo, hi = self.extreme_quantiles
        if not 0 <= lo < hi <= 1:
            raise ValueError("extreme_quantiles must satisfy 0 <= low < high <= 1")


class PredictionError(Exception):
    """The model failed while predicting; message is safe to show to users."""


# =====================================================================================
# Generating predictions
# =====================================================================================
def generate_predictions(model: Any, info: ModelInfo, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """
    One row per input row: `prediction`, and for classifiers with probabilities,
    `probability_<class>` columns plus `confidence` (the highest class probability).
    Labels are never passed to the model.
    """
    X = prepare_features(df, features)
    try:
        pred = model.predict(X)
    except Exception as exc:  # noqa: BLE001
        raise PredictionError(f"The model failed while predicting ({type(exc).__name__}).") from exc
    out = pd.DataFrame({PRED_COL: np.asarray(pred)}, index=df.index)

    if info.task_type == "classification" and info.supports_predict_proba:
        try:
            proba = np.asarray(model.predict_proba(X), dtype=float)
        except Exception:  # noqa: BLE001 — probabilities are optional
            proba = None
        if proba is not None and proba.ndim == 2:
            classes = info.classes or list(range(proba.shape[1]))
            for j, c in enumerate(classes):
                out[f"{PROBA_PREFIX}{c}"] = proba[:, j]
            out[CONF_COL] = proba.max(axis=1)
    return out


def build_prediction_table(new_df: pd.DataFrame, predictions: pd.DataFrame, task_type: str,
                           target: str | None = None) -> pd.DataFrame:
    """Downloadable table: original columns + predictions (+ `error` or `correct` when labels exist)."""
    table = pd.concat([new_df.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
    if target and target in new_df.columns:
        actual = new_df[target].reset_index(drop=True)
        pred = predictions[PRED_COL].reset_index(drop=True)
        if task_type == "regression":
            table["error"] = np.where(actual.notna(), pred - actual, np.nan)
        else:
            table["correct"] = np.where(actual.notna(), _same_label(actual, pred), None)
    return table


def _same_label(actual: pd.Series, pred: pd.Series) -> np.ndarray:
    """Compare labels numerically when both are numbers (so 1.0 == 1), otherwise as text."""
    a_num = pd.to_numeric(actual, errors="coerce")
    p_num = pd.to_numeric(pred, errors="coerce")
    if a_num.notna().sum() == actual.notna().sum() and p_num.notna().all():
        return (a_num == p_num).to_numpy()
    return (actual.astype(str) == pred.astype(str)).to_numpy()


# =====================================================================================
# Comparing reference vs new predictions
# =====================================================================================
@dataclass
class PredictionAnalysisResult:
    task_type: str
    n_reference: int
    n_new: int
    status: str                              # same vocabulary as drift statuses
    explanation: str
    summary: dict[str, Any] = field(default_factory=dict)
    tests: list[dict] = field(default_factory=list)       # FeatureDriftResult dicts for prediction signals
    anomalies: list[dict] = field(default_factory=list)
    charts: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _anomaly(code: str, message: str, **details) -> dict:
    return {"code": code, "message": message, **details}


def analyze_predictions(info: ModelInfo, ref_pred: pd.DataFrame, new_pred: pd.DataFrame,
                        drift_config: DriftConfig | None = None,
                        config: PredictionConfig | None = None) -> PredictionAnalysisResult:
    cfg = config or PredictionConfig()
    dcfg = drift_config or DriftConfig()
    dcfg = replace(dcfg, multivariate_check=False)
    anomalies: list[dict] = []
    summary: dict[str, Any] = {}
    limitations = ["A change in predictions does not by itself prove the model is less accurate; "
                   "predictions are expected to change when inputs change. Labels are needed to confirm degradation."]

    if info.task_type == "classification":
        signals = {"predicted_class": "categorical"}
        ref_sig = pd.DataFrame({"predicted_class": ref_pred[PRED_COL].astype(str)})
        new_sig = pd.DataFrame({"predicted_class": new_pred[PRED_COL].astype(str)})
        if CONF_COL in new_pred and CONF_COL in ref_pred:
            signals["confidence"] = "numeric"
            ref_sig["confidence"] = ref_pred[CONF_COL].to_numpy()
            new_sig["confidence"] = new_pred[CONF_COL].to_numpy()
        else:
            limitations.append("The model does not provide probabilities, so confidence could not be analysed.")

        r_share = ref_sig["predicted_class"].value_counts(normalize=True)
        n_share = new_sig["predicted_class"].value_counts(normalize=True)
        summary["class_share"] = {
            c: {"reference": float(r_share.get(c, 0)), "new": float(n_share.get(c, 0))}
            for c in sorted(set(r_share.index) | set(n_share.index))}
        new_only = sorted(set(n_share.index) - set(r_share.index))
        if new_only:
            anomalies.append(_anomaly("new_predicted_class",
                                      f"The model now predicts class(es) {new_only} that it never predicted on the "
                                      "reference data.", classes=new_only))
        if "confidence" in signals:
            thr = cfg.low_confidence_threshold
            low_r = float((ref_sig["confidence"] < thr).mean())
            low_n = float((new_sig["confidence"] < thr).mean())
            summary["confidence"] = {"mean_reference": float(ref_sig["confidence"].mean()),
                                     "mean_new": float(new_sig["confidence"].mean()),
                                     "low_confidence_threshold": thr,
                                     "low_confidence_share_reference": low_r,
                                     "low_confidence_share_new": low_n}
            if low_n - low_r >= cfg.anomaly_margin:
                anomalies.append(_anomaly(
                    "more_low_confidence",
                    f"{low_n:.1%} of new predictions have confidence below {thr:.0%}, versus {low_r:.1%} on the "
                    "reference data. The model is less certain about the new data.",
                    reference_share=low_r, new_share=low_n))
    else:
        signals = {"predicted_value": "numeric"}
        # Non-finite outputs are reported as an anomaly below and excluded from the statistics.
        ref_v = ref_pred[PRED_COL].astype(float).replace([np.inf, -np.inf], np.nan)
        new_v = new_pred[PRED_COL].astype(float).replace([np.inf, -np.inf], np.nan)
        ref_sig, new_sig = pd.DataFrame({"predicted_value": ref_v}), pd.DataFrame({"predicted_value": new_v})
        lo_q, hi_q = cfg.extreme_quantiles
        lo, hi = np.nanquantile(ref_v, [lo_q, hi_q])
        expected = lo_q + (1 - hi_q)
        extreme = float(((new_v < lo) | (new_v > hi)).sum() / max(new_v.notna().sum(), 1))
        summary["predicted_value"] = {
            "reference": {"mean": float(ref_v.mean()), "median": float(ref_v.median()), "std": float(ref_v.std()),
                          "min": float(ref_v.min()), "max": float(ref_v.max())},
            "new": {"mean": float(new_v.mean()), "median": float(new_v.median()), "std": float(new_v.std()),
                    "min": float(new_v.min()), "max": float(new_v.max())},
            "extreme_share_new": extreme, "extreme_share_expected": expected,
            "reference_central_range": [float(lo), float(hi)]}
        if extreme - expected >= cfg.anomaly_margin:
            anomalies.append(_anomaly(
                "extreme_predictions",
                f"{extreme:.1%} of new predictions fall outside the reference predictions' "
                f"{lo_q:.0%}–{hi_q:.0%} range ({lo:,.4g} to {hi:,.4g}); about {expected:.0%} is normal.",
                share=extreme, expected=expected))

    nonfinite = int((~np.isfinite(pd.to_numeric(new_pred[PRED_COL], errors="coerce").to_numpy(dtype=float))).sum()) \
        if info.task_type == "regression" else 0
    if nonfinite:
        anomalies.append(_anomaly("non_finite_predictions", f"{nonfinite} predictions are NaN or infinite.",
                                  count=nonfinite))

    drift = detect_drift(ref_sig, new_sig, list(signals), signals, dcfg)
    tests = [f.to_dict() for f in drift.features]
    statuses = [f.status for f in drift.features]
    if DRIFT in statuses:
        status = DRIFT
    elif INCONCLUSIVE in statuses:
        status = INCONCLUSIVE
    else:
        status = drift.status if drift.status != "Partial Drift" else DRIFT

    changed = [f.feature for f in drift.features if f.status == DRIFT]
    if changed:
        expl = f"The model's output distribution has shifted ({', '.join(changed)}). "
    elif status == INCONCLUSIVE:
        expl = "Evidence of a change in the model's outputs is mixed. "
    else:
        expl = "The model's outputs look similar to the reference. "
    if info.task_type == "classification":
        top = max(summary["class_share"].items(),
                  key=lambda kv: abs(kv[1]["new"] - kv[1]["reference"]))
        expl += (f"Largest class change: '{top[0]}' {top[1]['reference']:.1%} → {top[1]['new']:.1%} of predictions. ")
        if "confidence" in summary:
            c = summary["confidence"]
            expl += f"Mean confidence {c['mean_reference']:.3f} → {c['mean_new']:.3f}. "
    else:
        s = summary["predicted_value"]
        expl += f"Mean prediction {s['reference']['mean']:,.4g} → {s['new']['mean']:,.4g}. "
    if anomalies:
        expl += f"{len(anomalies)} anomaly signal(s) found. "
    expl += "This describes behaviour, not accuracy."

    charts = {f.feature: f.chart for f in drift.features}
    return PredictionAnalysisResult(info.task_type, len(ref_pred), len(new_pred), status, expl,
                                    summary, tests, anomalies, charts, limitations)
