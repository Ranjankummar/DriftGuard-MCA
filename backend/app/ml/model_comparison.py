"""
Fair comparison of the existing model and a candidate model.

Fairness rules:
  * Both models are scored on the SAME independent test rows, which the candidate never
    saw during fitting or selection.
  * The existing model is used exactly as it is (it is not refitted).
  * The decision uses ONE primary metric (macro F1 / RMSE), with a PAIRED bootstrap:
    each resample draws the same test rows for both models, so the comparison
    measures the difference between models, not between samples.

Acceptance criteria (ComparisonConfig, all configurable):
  1. Improvement on the primary metric >= `min_relative_improvement` (default 2 %)
  2. The 95 % paired-bootstrap interval of the improvement is entirely above 0
  3. No secondary metric worsens by more than `max_secondary_worsening` (default 5 %)
  Backward-compatibility (performance on held-out OLD data) is reported and produces a
  warning if the candidate is much worse there, because the old situation may return.

Decision: "Recommend Replacement" | "Inconclusive" | "Do Not Replace".
Even "Recommend Replacement" never replaces anything: a person must approve (model_lifecycle.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.ml.performance_evaluation import (
    PRIMARY_METRIC, _macro_f1_codes, _rmse, classification_report_full, regression_report_full,
)

RECOMMEND, INCONCLUSIVE_DECISION, DO_NOT_REPLACE = "Recommend Replacement", "Inconclusive", "Do Not Replace"
HIGHER_IS_BETTER = {"accuracy": True, "balanced_accuracy": True, "precision": True, "recall": True, "f1": True,
                    "roc_auc": True, "mae": False, "rmse": False, "r2": True}


@dataclass(frozen=True)
class ComparisonConfig:
    min_relative_improvement: float = 0.02
    max_secondary_worsening: float = 0.05
    max_reference_worsening: float = 0.10      # backward-compatibility warning threshold
    bootstrap_iterations: int = 1000
    confidence_level: float = 0.95
    random_seed: int = 42

    def __post_init__(self):
        if self.min_relative_improvement < 0 or self.max_secondary_worsening < 0:
            raise ValueError("thresholds must be non-negative")
        if self.bootstrap_iterations < 100 or not 0.5 < self.confidence_level < 1:
            raise ValueError("invalid bootstrap settings")


@dataclass
class ComparisonResult:
    task_type: str
    primary_metric: str
    n_test: int
    existing_metrics: dict
    candidate_metrics: dict
    metric_changes: list[dict]
    paired_bootstrap: dict
    decision: str
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    backward_compatibility: dict | None = None
    criteria: list[dict] = field(default_factory=list)
    requires_approval: bool = True              # always True

    def to_dict(self) -> dict:
        return asdict(self)


def _scores(model, X, task_type):
    pred = np.asarray(model.predict(X))
    proba = None
    if task_type == "classification" and hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X))
        except Exception:  # noqa: BLE001
            proba = None
    return pred, proba


def _report(task_type, y, pred, proba, classes):
    if task_type == "regression":
        return regression_report_full(y, pred)["metrics"]
    return classification_report_full(np.asarray(y), pred, proba, classes)["metrics"]


def paired_bootstrap(task_type: str, y: np.ndarray, pred_old: np.ndarray, pred_new: np.ndarray,
                     iterations: int = 1000, level: float = 0.95, seed: int = 42) -> dict[str, float]:
    """
    Improvement of the candidate over the existing model on the primary metric
    (positive = candidate better, for both F1 and RMSE), with a paired percentile CI.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if task_type == "classification":
        cats = pd.Index(pd.unique(np.concatenate([np.asarray(y, dtype=object), np.asarray(pred_old, dtype=object),
                                                  np.asarray(pred_new, dtype=object)])))
        t, a, b = (cats.get_indexer(np.asarray(v, dtype=object)) for v in (y, pred_old, pred_new))
        k = len(cats)
        gain = lambda idx: _macro_f1_codes(t[idx], b[idx], k) - _macro_f1_codes(t[idx], a[idx], k)  # noqa: E731
    else:
        t, a, b = (np.asarray(v, dtype=float) for v in (y, pred_old, pred_new))
        gain = lambda idx: _rmse(t[idx], a[idx]) - _rmse(t[idx], b[idx])  # noqa: E731
    observed = gain(np.arange(n))
    diffs = np.array([gain(rng.integers(0, n, n)) for _ in range(iterations)])
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"observed_improvement": float(observed), "ci_low": float(lo), "ci_high": float(hi),
            "share_of_resamples_candidate_better": float(np.mean(diffs > 0)),
            "level": level, "iterations": iterations}


def compare_models(existing: Any, candidate: Any, X_test: pd.DataFrame, y_test: pd.Series, task_type: str,
                   classes: list | None = None, X_reference_check: pd.DataFrame | None = None,
                   y_reference_check: pd.Series | None = None,
                   config: ComparisonConfig | None = None) -> ComparisonResult:
    cfg = config or ComparisonConfig()
    metric, higher = PRIMARY_METRIC[task_type]
    y = np.asarray(y_test)
    p_old, pr_old = _scores(existing, X_test, task_type)
    p_new, pr_new = _scores(candidate, X_test, task_type)
    m_old = _report(task_type, y, p_old, pr_old, classes)
    m_new = _report(task_type, y, p_new, pr_new, classes)

    changes = []
    for name, hb in HIGHER_IS_BETTER.items():
        a, b = m_old.get(name), m_new.get(name)
        if a is None or b is None:
            continue
        improvement = (b - a) if hb else (a - b)          # positive = candidate better
        rel = improvement / abs(a) if a else 0.0
        changes.append({"metric": name, "existing": a, "candidate": b, "improvement": improvement,
                        "relative_improvement": rel, "primary": name == metric,
                        "direction": "better" if improvement > 1e-12 else "worse" if improvement < -1e-12 else "same"})

    bs = paired_bootstrap(task_type, y, p_old, p_new, cfg.bootstrap_iterations, cfg.confidence_level, cfg.random_seed)
    primary = next(c for c in changes if c["primary"])
    rel = primary["relative_improvement"]

    c1 = rel >= cfg.min_relative_improvement
    c2 = bs["ci_low"] > 0
    worst_secondary = min((c for c in changes if not c["primary"]), key=lambda c: c["relative_improvement"],
                          default=None)
    c3 = worst_secondary is None or worst_secondary["relative_improvement"] >= -cfg.max_secondary_worsening
    pct = int(cfg.confidence_level * 100)
    criteria = [
        {"id": "C1", "criterion": f"{metric.upper()} improves by at least {cfg.min_relative_improvement:.0%}",
         "passed": c1, "detail": f"relative improvement {rel:+.2%}"},
        {"id": "C2", "criterion": f"{pct}% paired-bootstrap interval of the improvement is above zero",
         "passed": c2, "detail": f"[{bs['ci_low']:+.4g}, {bs['ci_high']:+.4g}]"},
        {"id": "C3", "criterion": f"no secondary metric worsens by more than {cfg.max_secondary_worsening:.0%}",
         "passed": c3, "detail": "worst: " + (f"{worst_secondary['metric']} {worst_secondary['relative_improvement']:+.2%}"
                                             if worst_secondary else "n/a")},
    ]

    reasons, warnings = [], []
    if c1 and c2 and c3:
        decision = RECOMMEND
        reasons.append(f"The candidate improves {metric.upper()} from {primary['existing']:.4f} to "
                       f"{primary['candidate']:.4f} ({rel:+.1%}) on {len(y)} independent test rows, and the "
                       f"{pct}% interval of the improvement [{bs['ci_low']:+.4g}, {bs['ci_high']:+.4g}] excludes zero.")
    elif bs["ci_high"] < 0 or rel <= -cfg.min_relative_improvement:
        decision = DO_NOT_REPLACE
        reasons.append(f"The candidate is worse than the existing model on {metric.upper()} "
                       f"({primary['existing']:.4f} → {primary['candidate']:.4f}, {rel:+.1%}).")
    elif not c1 and not c2:
        decision = DO_NOT_REPLACE
        reasons.append(f"No meaningful improvement: {metric.upper()} {primary['existing']:.4f} → "
                       f"{primary['candidate']:.4f} ({rel:+.1%}); replacing the model would add risk without benefit.")
    else:
        decision = INCONCLUSIVE_DECISION
        if not c1:
            reasons.append(f"The improvement is statistically reliable but small ({rel:+.1%}, below "
                           f"{cfg.min_relative_improvement:.0%}).")
        if not c2:
            reasons.append(f"The improvement ({rel:+.1%}) is not statistically reliable: the {pct}% interval "
                           f"[{bs['ci_low']:+.4g}, {bs['ci_high']:+.4g}] includes zero. More test data would help.")
        if not c3:
            reasons.append(f"A secondary metric worsens too much: {worst_secondary['metric']} "
                           f"{worst_secondary['relative_improvement']:+.1%}.")

    backward = None
    if X_reference_check is not None and y_reference_check is not None and len(y_reference_check) > 0:
        yr = np.asarray(y_reference_check)
        ro, rro = _scores(existing, X_reference_check, task_type)
        rn, rrn = _scores(candidate, X_reference_check, task_type)
        a = _report(task_type, yr, ro, rro, classes)[metric]
        b = _report(task_type, yr, rn, rrn, classes)[metric]
        imp = (b - a) if higher else (a - b)
        rel_b = imp / abs(a) if a else 0.0
        backward = {"metric": metric, "existing": a, "candidate": b, "relative_improvement": rel_b,
                    "n": int(len(yr)), "note": "held-out rows from the OLD (reference) data, unseen by the candidate"}
        if rel_b <= -cfg.max_reference_worsening:
            warnings.append(f"On held-out OLD data the candidate is {abs(rel_b):.1%} worse ({metric.upper()} "
                            f"{a:.4f} → {b:.4f}). If the old situation returns (recurring drift), the candidate "
                            "may perform poorly; keep the previous model available for rollback.")

    return ComparisonResult(task_type, metric, int(len(y)), m_old, m_new, changes, bs, decision, reasons,
                            warnings, backward, criteria)
