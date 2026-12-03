"""
Model performance evaluation — only possible when actual labels exist.

Classification : accuracy, balanced accuracy, precision, recall, F1 (macro), ROC-AUC
                 (when probabilities exist and the labels contain >= 2 classes),
                 confusion matrix, per-class report.
Regression     : MAE, RMSE, R², mean error (bias). No classification metrics, ever.

Reference vs new comparison
    Degradation is judged on ONE primary metric chosen in advance (macro F1 for
    classification, RMSE for regression), so we do not go fishing across many metrics.
    Like drift detection, a verdict needs BOTH:
      * statistical evidence  — the 95 % bootstrap confidence interval of the change
                                lies entirely on the "worse" side, and
      * practical size        — the relative change exceeds a tolerance
                                (default 5 % for F1, 10 % for RMSE).

    Statuses: Degradation Confirmed | Minor Degradation | Possible Degradation |
              No Significant Degradation | Improved |
              Baseline Unavailable | Insufficient Labels | Not Evaluated

Without labels nothing is calculated and nothing is guessed: the status is
"Not Evaluated" and the result says degradation cannot be confirmed. This is a
scientific limitation, not a bug.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_recall_fscore_support, precision_score, r2_score, recall_score,
    roc_auc_score,
)

# Which metric decides "better", and whether higher is better.
PRIMARY_METRIC = {"classification": ("f1", True), "regression": ("rmse", False)}

CONFIRMED, MINOR, POSSIBLE, NO_DEGRADATION, IMPROVED = (
    "Degradation Confirmed", "Minor Degradation", "Possible Degradation",
    "No Significant Degradation", "Improved")
BASELINE_UNAVAILABLE, INSUFFICIENT_LABELS, NOT_EVALUATED = (
    "Baseline Unavailable", "Insufficient Labels", "Not Evaluated")


# =====================================================================================
# Core metric functions (also used by baseline training in Phase 2)
# =====================================================================================
def classification_metrics(y_true, y_pred, y_score=None, classes=None) -> dict[str, float | None]:
    """
    Macro-averaged precision/recall/F1 (every class counts equally; works for binary and
    multiclass). ROC-AUC only with probability scores and >= 2 classes in y_true;
    otherwise None (never a made-up value).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": None,
    }
    if y_score is not None and len(np.unique(y_true)) >= 2:
        y_score = np.asarray(y_score)
        try:
            if y_score.ndim == 2 and y_score.shape[1] == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score[:, 1]))
            elif y_score.ndim == 2:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_score, multi_class="ovr", average="macro", labels=classes))
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = None  # e.g. a class in y_true the model never learned
    return metrics


def regression_metrics(y_true, y_pred) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None,
    }


def evaluate_model(model, X, y, task_type: str) -> dict[str, float | None]:
    """Evaluate a fitted model/pipeline on (X, y) with metrics suited to the task."""
    y_pred = model.predict(X)
    if task_type == "classification":
        y_score = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        return classification_metrics(y, y_pred, y_score, classes=getattr(model, "classes_", None))
    if task_type == "regression":
        return regression_metrics(y, y_pred)
    raise ValueError(f"Unknown task type: {task_type!r}")


# =====================================================================================
# Extended reports
# =====================================================================================
def align_labels(y: pd.Series, classes: list | None) -> pd.Series:
    """
    A label column with blanks is read as float (1.0, 0.0). If the model's classes are
    integers and the labels are whole numbers, convert so 1.0 matches class 1.
    Values are not otherwise changed.
    """
    if not classes or not pd.api.types.is_numeric_dtype(y):
        return y
    if all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in classes):
        vals = y.to_numpy(dtype=float)
        if np.all(np.isclose(vals, np.round(vals))):
            return pd.Series(np.round(vals).astype(int), index=y.index, name=y.name)
    return y


def classification_report_full(y_true, y_pred, y_score=None, classes=None) -> dict[str, Any]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = classification_metrics(y_true, y_pred, y_score, classes)
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    labels = list(classes) if classes is not None else []
    for v in list(np.unique(y_true)) + list(np.unique(y_pred)):
        v = v.item() if hasattr(v, "item") else v
        if v not in labels:
            labels.append(v)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "metrics": m,
        "confusion_matrix": {"labels": [str(x) for x in labels], "matrix": cm.tolist(),
                             "note": "rows = actual class, columns = predicted class"},
        "per_class": [{"class": str(c), "precision": float(pi), "recall": float(ri), "f1": float(fi),
                       "support": int(si)} for c, pi, ri, fi, si in zip(labels, p, r, f, s)],
        "label_share": {str(k): float(v) for k, v in pd.Series(y_true).value_counts(normalize=True).items()},
        "n": int(len(y_true)),
    }


def regression_report_full(y_true, y_pred) -> dict[str, Any]:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    m = regression_metrics(y_true, y_pred)
    m["mean_error"] = float(np.mean(y_pred - y_true))      # bias: + over-predicts, - under-predicts
    return {"metrics": m, "n": int(len(y_true)),
            "actual_mean": float(np.mean(y_true)), "prediction_mean": float(np.mean(y_pred))}


# =====================================================================================
# Fast primary metrics for the bootstrap (verified against scikit-learn in tests)
# =====================================================================================
def _macro_f1_codes(t: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro F1 from integer-coded labels, averaging over classes present (like scikit-learn)."""
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    present = (support + predicted) > 0
    denom = support + predicted              # = 2tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def _rmse(t: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - t) ** 2)))


def bootstrap_change(task_type: str, ref_true, ref_pred, new_true, new_pred,
                     iterations: int = 1000, level: float = 0.95, seed: int = 42) -> dict[str, float]:
    """
    Two-sample bootstrap of (primary metric on new) − (primary metric on reference):
    resample each evaluation set with replacement, recompute both metrics, repeat.
    The middle `level` share of the differences is the confidence interval.
    """
    rng = np.random.default_rng(seed)
    if task_type == "classification":
        cats = pd.Index(pd.unique(np.concatenate([np.asarray(ref_true, dtype=object), np.asarray(ref_pred, dtype=object),
                                                  np.asarray(new_true, dtype=object), np.asarray(new_pred, dtype=object)])))
        code = lambda a: cats.get_indexer(np.asarray(a, dtype=object))  # noqa: E731
        rt, rp, nt, npred = code(ref_true), code(ref_pred), code(new_true), code(new_pred)
        k = len(cats)
        metric = lambda t, p: _macro_f1_codes(t, p, k)  # noqa: E731
    else:
        rt, rp = np.asarray(ref_true, float), np.asarray(ref_pred, float)
        nt, npred = np.asarray(new_true, float), np.asarray(new_pred, float)
        metric = _rmse
    observed = metric(nt, npred) - metric(rt, rp)
    diffs = np.empty(iterations)
    nr, nn = len(rt), len(nt)
    for i in range(iterations):
        a = rng.integers(0, nr, nr)
        b = rng.integers(0, nn, nn)
        diffs[i] = metric(nt[b], npred[b]) - metric(rt[a], rp[a])
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"observed_change": float(observed), "ci_low": float(lo), "ci_high": float(hi),
            "level": level, "iterations": iterations}


# =====================================================================================
# Reference vs new evaluation
# =====================================================================================
@dataclass(frozen=True)
class PerformanceConfig:
    # Fewer labelled rows than this -> metrics shown but no degradation verdict.
    min_labelled_rows: int = 30
    bootstrap_iterations: int = 1000
    confidence_level: float = 0.95
    # Practical-size tolerances on the primary metric (policy choices, configurable):
    classification_tolerance: float = 0.05   # relative drop in macro F1
    regression_tolerance: float = 0.10       # relative rise in RMSE
    # Flag a secondary metric whose relative change exceeds this.
    secondary_flag: float = 0.05
    random_seed: int = 42

    def __post_init__(self):
        if self.min_labelled_rows < 2 or self.bootstrap_iterations < 100:
            raise ValueError("min_labelled_rows >= 2 and bootstrap_iterations >= 100 required")
        if not 0.5 < self.confidence_level < 1:
            raise ValueError("confidence_level must be in (0.5, 1)")


@dataclass
class PerformanceResult:
    task_type: str
    status: str
    labels_available: bool
    explanation: str
    primary_metric: str | None = None
    reference: dict | None = None            # full report on reference data
    new: dict | None = None                  # full report on new data
    comparison: list[dict] = field(default_factory=list)   # per-metric changes
    degradation_test: dict | None = None     # bootstrap result for the primary metric
    indicators: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    charts: dict[str, Any] = field(default_factory=dict)

    @property
    def degradation_confirmed(self) -> bool:
        return self.status == CONFIRMED

    def to_dict(self) -> dict:
        d = asdict(self)
        d["degradation_confirmed"] = self.degradation_confirmed
        return d


def _labelled(df: pd.DataFrame, pred: pd.DataFrame, target: str, classes):
    if target not in df.columns:
        return None
    mask = df[target].notna().to_numpy()
    y = align_labels(df.loc[mask, target], classes)
    return y.reset_index(drop=True), pred.loc[mask].reset_index(drop=True)


def _report(task_type, y, pred, classes):
    from app.ml.prediction_analysis import CONF_COL, PRED_COL, PROBA_PREFIX  # local: avoid import cycle
    if task_type == "regression":
        return regression_report_full(y, pred[PRED_COL])
    proba_cols = [c for c in pred.columns if c.startswith(PROBA_PREFIX)]
    score = pred[proba_cols].to_numpy() if proba_cols else None
    _ = CONF_COL
    return classification_report_full(y.to_numpy(), pred[PRED_COL].to_numpy(), score, classes)


def _scatter_sample(y, pred, k: int = 400, seed: int = 0) -> list[dict]:
    idx = np.random.default_rng(seed).choice(len(y), min(k, len(y)), replace=False)
    return [{"actual": float(y.iloc[i]), "predicted": float(pred.iloc[i])} for i in sorted(idx)]


def evaluate_performance(task_type: str, classes: list | None, ref_df: pd.DataFrame, new_df: pd.DataFrame,
                         target: str | None, ref_pred: pd.DataFrame, new_pred: pd.DataFrame,
                         config: PerformanceConfig | None = None) -> PerformanceResult:
    from app.ml.prediction_analysis import PRED_COL
    cfg = config or PerformanceConfig()
    metric, higher_better = PRIMARY_METRIC[task_type]
    no_labels_msg = ("Actual labels are not available for the new data, so model performance was NOT calculated. "
                     "Actual performance degradation cannot be confirmed or ruled out. Drift and prediction "
                     "changes are warning signs only.")

    new_l = _labelled(new_df, new_pred, target, classes) if target else None
    if new_l is None or len(new_l[0]) == 0:
        return PerformanceResult(task_type, NOT_EVALUATED, False, no_labels_msg,
                                 limitations=["No labels: performance degradation cannot be confirmed."])

    y_new, p_new = new_l
    rep_new = _report(task_type, y_new, p_new, classes)
    result = PerformanceResult(task_type, NO_DEGRADATION, True, "", metric, new=rep_new)
    n_unl = int(new_df[target].isna().sum())
    if n_unl:
        result.limitations.append(f"{n_unl} new rows had no label and were excluded from performance metrics.")

    if len(y_new) < cfg.min_labelled_rows:
        result.status = INSUFFICIENT_LABELS
        result.explanation = (f"Only {len(y_new)} labelled rows (minimum {cfg.min_labelled_rows}); metrics are "
                              "shown for information but are too uncertain to judge degradation.")
        return result

    ref_l = _labelled(ref_df, ref_pred, target, classes)
    if ref_l is None or len(ref_l[0]) < cfg.min_labelled_rows:
        result.status = BASELINE_UNAVAILABLE
        result.explanation = ("New-data performance was measured, but the reference dataset has no (or too few) "
                              f"labels for '{target}', so there is no baseline to compare against.")
        result.limitations.append("Without reference labels, a change in performance cannot be measured.")
        return result

    y_ref, p_ref = ref_l
    rep_ref = _report(task_type, y_ref, p_ref, classes)
    result.reference = rep_ref
    result.limitations.append(
        "The reference metrics are an unbiased baseline only if the reference data was NOT used to train the "
        "model; if it was, the baseline is optimistic and degradation is overstated.")

    # ---- per-metric comparison ----
    better_if_higher = {"accuracy": True, "balanced_accuracy": True, "precision": True, "recall": True,
                        "f1": True, "roc_auc": True, "mae": False, "rmse": False, "r2": True, "mean_error": None}
    for name, ref_v in rep_ref["metrics"].items():
        new_v = rep_new["metrics"].get(name)
        if ref_v is None or new_v is None:
            continue
        change = new_v - ref_v
        rel = change / abs(ref_v) if ref_v else None
        hb = better_if_higher.get(name)
        if hb is None:
            direction = "n/a"
        elif abs(change) < 1e-12:
            direction = "unchanged"
        else:
            direction = "better" if (change > 0) == hb else "worse"
        flagged = direction == "worse" and rel is not None and abs(rel) >= cfg.secondary_flag
        result.comparison.append({"metric": name, "reference": ref_v, "new": new_v, "change": change,
                                  "relative_change": rel, "direction": direction, "flagged": flagged,
                                  "primary": name == metric})
        if flagged and name != metric:
            result.indicators.append(f"{name} worsened {ref_v:.4g} → {new_v:.4g} ({rel:+.1%}).")

    # ---- primary metric: bootstrap + tolerance ----
    bs = bootstrap_change(task_type, y_ref.to_numpy(), p_ref[PRED_COL].to_numpy(), y_new.to_numpy(),
                          p_new[PRED_COL].to_numpy(), cfg.bootstrap_iterations, cfg.confidence_level,
                          cfg.random_seed)
    ref_v, new_v = rep_ref["metrics"][metric], rep_new["metrics"][metric]
    worse = (ref_v - new_v) if higher_better else (new_v - ref_v)        # > 0 means worse
    rel_worse = worse / abs(ref_v) if ref_v else 0.0
    sig_worse = (bs["ci_high"] < 0) if higher_better else (bs["ci_low"] > 0)
    sig_better = (bs["ci_low"] > 0) if higher_better else (bs["ci_high"] < 0)
    tol = cfg.classification_tolerance if task_type == "classification" else cfg.regression_tolerance
    big = rel_worse >= tol
    bs.update(metric=metric, relative_worsening=rel_worse, tolerance=tol,
              statistically_worse=sig_worse, statistically_better=sig_better)
    result.degradation_test = bs

    if sig_worse and big:
        result.status, verdict = CONFIRMED, "Performance degradation is confirmed: the worsening is both statistically clear and practically large."
    elif sig_worse:
        result.status, verdict = MINOR, "Performance is measurably worse, but by less than the practical tolerance."
    elif big:
        result.status, verdict = POSSIBLE, "The worsening is large, but the uncertainty is too high to confirm it (often few labelled rows)."
    elif sig_better:
        result.status, verdict = IMPROVED, "Performance is measurably better than on the reference data."
    else:
        result.status, verdict = NO_DEGRADATION, "No significant performance change."

    pct = int(cfg.confidence_level * 100)
    result.explanation = (
        f"Primary metric {metric.upper()} ({'higher' if higher_better else 'lower'} is better): "
        f"{ref_v:.4f} (reference) → {new_v:.4f} (new), "
        f"{'worse' if worse > 0 else 'better' if worse < 0 else 'unchanged'} by {abs(rel_worse):.1%}. "
        f"{pct}% bootstrap CI of the change: [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]; tolerance {tol:.0%}. "
        f"{verdict}")

    # ---- context notes ----
    if task_type == "classification":
        rs, ns = rep_ref["label_share"], rep_new["label_share"]
        shift = max(abs(ns.get(k, 0) - rs.get(k, 0)) for k in set(rs) | set(ns))
        if shift >= 0.10:
            result.limitations.append(
                f"The class balance of the actual labels changed by up to {shift:.0%} points. Accuracy is sensitive "
                "to class balance; macro F1 and balanced accuracy are more reliable here.")
    else:
        bias_r, bias_n = rep_ref["metrics"]["mean_error"], rep_new["metrics"]["mean_error"]
        # Flag bias that has grown and is a meaningful part of the error (|bias| >= 25 % of RMSE).
        if abs(bias_n) > 2 * abs(bias_r) and abs(bias_n) >= 0.25 * rep_new["metrics"]["rmse"]:
            result.indicators.append(
                f"Systematic bias: predictions are on average {bias_n:+,.4g} away from actual values "
                f"(reference {bias_r:+,.4g}) — the model consistently {'over' if bias_n > 0 else 'under'}-predicts.")

    # ---- chart data ----
    result.charts["metrics"] = [{"metric": c["metric"], "reference": c["reference"], "new": c["new"]}
                                for c in result.comparison if c["metric"] != "mean_error"]
    if task_type == "classification":
        result.charts["confusion_reference"] = rep_ref["confusion_matrix"]
        result.charts["confusion_new"] = rep_new["confusion_matrix"]
    else:
        result.charts["predicted_vs_actual"] = {
            "reference": _scatter_sample(y_ref, p_ref[PRED_COL]), "new": _scatter_sample(y_new, p_new[PRED_COL], seed=1)}
    return result
