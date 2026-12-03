"""
Drift detection engine: turns statistical results into explainable decisions.

For every feature:
    numeric      -> Kolmogorov-Smirnov test  + PSI (quantile bins)
    categorical  -> Chi-square test          + PSI (per category)

Then, across all features:
    Holm-Bonferroni correction of the p-values (controls false alarms when many
    features are tested at once).

Decision matrix per feature — statistical evidence AND practical size are BOTH required:

                                | PSI < moderate (small shift) | PSI >= moderate (sizeable shift)
    ----------------------------+------------------------------+---------------------------------
    adjusted p <  alpha (signif)| Inconclusive  (real but tiny | Drift Detected
                                |  - typical of large samples) |
    adjusted p >= alpha         | No Significant Drift         | Inconclusive (big change, but
                                |                              |  test cannot confirm - small n)

    + "Insufficient Data" when either side has fewer than `min_samples` non-missing values
    + "Inconclusive" when a test's assumptions are not met (e.g. sparse chi-square table)

Dataset level: share of tested features with Drift Detected, plus an optional
multivariate "domain classifier" check that can see changes in feature combinations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.ml.drift_statistics import (
    adaptive_psi_bins, chi_square_test, holm_bonferroni, ks_test, psi_categorical, psi_numeric,
)
from app.ml.preprocessing import feature_kind

FeatureStatus = Literal["No Significant Drift", "Drift Detected", "Inconclusive", "Insufficient Data"]
NO_DRIFT, DRIFT, INCONCLUSIVE, INSUFFICIENT = (
    "No Significant Drift", "Drift Detected", "Inconclusive", "Insufficient Data")


# =====================================================================================
# Configuration — every threshold documented with its purpose and limitation
# =====================================================================================
@dataclass(frozen=True)
class DriftConfig:
    # Significance level for the (corrected) p-values: the accepted chance of a false alarm
    # across ALL features (family-wise). 0.05 is the scientific convention, not a law.
    alpha: float = 0.05
    # "holm" (default) or "none" (only for comparison experiments; inflates false alarms).
    correction: Literal["holm", "none"] = "holm"
    # PSI bands. Industry rule of thumb from credit-risk modelling: < 0.10 stable,
    # 0.10–0.25 moderate shift, > 0.25 major shift. Conventions, not statistical tests.
    psi_moderate: float = 0.10
    psi_major: float = 0.25
    psi_max_bins: int = 10
    psi_epsilon: float = 1e-4          # floor for empty bins (avoids log(0))
    # Fewer non-missing values than this on either side -> "Insufficient Data".
    # Tests still compute below this, but have very little power to detect anything.
    min_samples: int = 30
    # Chi-square reliability (Cochran): expected count per cell.
    chi2_min_expected: float = 5.0
    # Dataset-level: share of tested features that must drift to call it "Dataset Drift".
    dataset_drift_share: float = 0.30
    # Missing-value rate change (percentage points) worth mentioning in explanations.
    missing_rate_change: float = 0.05
    # Consecutive drifting windows required before acting (used by the research framework).
    persistence_windows: int = 3
    # Multivariate check (domain classifier). AUC 0.5 = indistinguishable.
    multivariate_check: bool = True
    multivariate_auc_threshold: float = 0.55
    multivariate_max_rows: int = 5000  # per side, to bound run time
    random_seed: int = 42
    # Chart data
    chart_bins: int = 20
    chart_max_categories: int = 15

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        if not 0 < self.psi_moderate < self.psi_major:
            raise ValueError("require 0 < psi_moderate < psi_major")
        if self.correction not in ("holm", "none"):
            raise ValueError("correction must be 'holm' or 'none'")
        if self.min_samples < 2 or self.persistence_windows < 1:
            raise ValueError("min_samples must be >= 2 and persistence_windows >= 1")
        if not 0 < self.dataset_drift_share <= 1:
            raise ValueError("dataset_drift_share must be in (0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


# =====================================================================================
# Result structures
# =====================================================================================
@dataclass
class FeatureDriftResult:
    feature: str
    feature_type: str                       # "numeric" | "categorical"
    test: str                               # "Kolmogorov-Smirnov" | "Chi-square"
    n_reference: int
    n_new: int
    statistic: float | None = None          # KS D or chi-square value
    p_value: float | None = None
    adjusted_p_value: float | None = None
    effect_size: float | None = None        # KS D (numeric) or Cramér's V (categorical)
    psi: float | None = None
    psi_band: str | None = None             # "stable" | "moderate" | "major"
    status: FeatureStatus = INCONCLUSIVE
    explanation: str = ""
    missing_rate_reference: float = 0.0
    missing_rate_new: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)
    chart: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MultivariateResult:
    performed: bool
    auc: float | None = None
    auc_std: float | None = None
    distinguishable: bool | None = None
    top_features: list[dict] = field(default_factory=list)
    explanation: str = ""


@dataclass
class DatasetDriftResult:
    status: str                             # "No Significant Drift" | "Partial Drift" | "Dataset Drift" | ...
    features: list[FeatureDriftResult]
    n_features: int
    n_tested: int
    n_drifted: int
    n_inconclusive: int
    n_insufficient: int
    drift_share: float
    multivariate: MultivariateResult
    explanation: str
    config: dict
    chart: dict[str, Any] = field(default_factory=dict)

    @property
    def drifted_features(self) -> list[str]:
        return [f.feature for f in self.features if f.status == DRIFT]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["drifted_features"] = self.drifted_features
        return d


# =====================================================================================
# Helpers
# =====================================================================================
def _psi_band(psi: float, cfg: DriftConfig) -> str:
    return "major" if psi >= cfg.psi_major else "moderate" if psi >= cfg.psi_moderate else "stable"


def _p(p: float | None) -> str:
    """Formatted with its comparison sign: '< 0.001' or '= 0.042'."""
    if p is None:
        return "= n/a"
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _num(x: float) -> str:
    """Readable number: 59,790 rather than 5.979e+04; 4 significant digits for small values."""
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def _numeric_summary(ref: np.ndarray, new: np.ndarray) -> dict:
    def s(x):
        return {"mean": float(np.mean(x)), "median": float(np.median(x)), "std": float(np.std(x, ddof=1))
                if len(x) > 1 else 0.0, "min": float(np.min(x)), "max": float(np.max(x))}
    summary = {"reference": s(ref), "new": s(new)}
    lo, hi = summary["reference"]["min"], summary["reference"]["max"]
    summary["new_outside_reference_range"] = float(np.mean((new < lo) | (new > hi)))
    return summary


def _categorical_summary(ref: np.ndarray, new: np.ndarray) -> dict:
    r = pd.Series(ref).astype(str).value_counts(normalize=True)
    n = pd.Series(new).astype(str).value_counts(normalize=True)
    cats = r.index.union(n.index)
    diff = (n.reindex(cats, fill_value=0) - r.reindex(cats, fill_value=0)).sort_values(key=np.abs, ascending=False)
    return {
        "reference_share": {k: float(v) for k, v in r.items()},
        "new_share": {k: float(v) for k, v in n.items()},
        "largest_changes": [{"category": k, "change": float(v)} for k, v in diff.head(3).items()],
        "new_categories": sorted(set(n.index) - set(r.index)),
        "disappeared_categories": sorted(set(r.index) - set(n.index)),
    }


def _numeric_chart(ref: np.ndarray, new: np.ndarray, bins: int) -> dict:
    """Shared-edge histogram (as shares) — ready for a Recharts bar/area chart."""
    both = np.concatenate([ref, new])
    lo, hi = np.percentile(both, [0.5, 99.5])     # trim extreme tails so the chart stays readable
    if lo == hi:
        lo, hi = float(both.min()) - 0.5, float(both.max()) + 0.5
    edges = np.linspace(lo, hi, bins + 1)
    r = np.histogram(np.clip(ref, lo, hi), edges)[0] / len(ref)
    n = np.histogram(np.clip(new, lo, hi), edges)[0] / len(new)
    return {"type": "histogram", "bins": [
        {"x0": float(a), "x1": float(b), "label": _num((a + b) / 2), "reference": float(rv), "new": float(nv)}
        for a, b, rv, nv in zip(edges[:-1], edges[1:], r, n)]}


def _categorical_chart(ref: np.ndarray, new: np.ndarray, k: int) -> dict:
    r = pd.Series(ref).astype(str).value_counts(normalize=True)
    n = pd.Series(new).astype(str).value_counts(normalize=True)
    cats = list((r.add(n, fill_value=0)).sort_values(ascending=False).index)
    shown, rest = cats[:k], cats[k:]
    rows = [{"category": c, "reference": float(r.get(c, 0)), "new": float(n.get(c, 0))} for c in shown]
    if rest:
        rows.append({"category": f"other ({len(rest)})", "reference": float(r.reindex(rest).fillna(0).sum()),
                     "new": float(n.reindex(rest).fillna(0).sum())})
    return {"type": "bar", "categories": rows}


# =====================================================================================
# Step 1: test one feature (no decision yet — p-values still need correction)
# =====================================================================================
def _test_feature(name: str, ref_s: pd.Series, new_s: pd.Series, kind: str, cfg: DriftConfig) -> FeatureDriftResult:
    ref = ref_s.dropna().to_numpy()
    new = new_s.dropna().to_numpy()
    res = FeatureDriftResult(
        feature=name, feature_type=kind,
        test="Kolmogorov-Smirnov" if kind == "numeric" else "Chi-square",
        n_reference=len(ref), n_new=len(new),
        missing_rate_reference=float(ref_s.isna().mean()) if len(ref_s) else 0.0,
        missing_rate_new=float(new_s.isna().mean()) if len(new_s) else 0.0,
    )
    if len(ref) < cfg.min_samples or len(new) < cfg.min_samples:
        res.status = INSUFFICIENT
        res.explanation = (f"Only {len(ref)} reference and {len(new)} new non-missing values; at least "
                           f"{cfg.min_samples} on each side are needed for a meaningful test.")
        return res

    if kind == "numeric":
        ref, new = ref.astype(float), new.astype(float)
        ks = ks_test(ref, new)
        res.statistic, res.p_value, res.effect_size = ks.statistic, ks.p_value, ks.statistic
        bins = adaptive_psi_bins(len(ref), len(new), cfg.psi_max_bins)
        psi = psi_numeric(ref, new, bins, cfg.psi_epsilon)
        res.summary = _numeric_summary(ref, new)
        res.chart = _numeric_chart(ref, new, cfg.chart_bins)
        if len(np.unique(ref)) < 20:
            res.notes.append("Few distinct values: the KS test is conservative here (tends to under-report drift).")
        if bins < cfg.psi_max_bins:
            res.notes.append(f"PSI used {bins} bins because of the small sample size.")
    else:
        chi = chi_square_test(ref, new, cfg.chi2_min_expected)
        psi = psi_categorical(ref, new, cfg.psi_epsilon)
        res.summary = _categorical_summary(ref, new)
        res.chart = _categorical_chart(ref, new, cfg.chart_max_categories)
        if chi.merged_categories:
            res.notes.append(f"Rare categories merged for the chi-square test: {chi.merged_categories[:5]}"
                             + (" ..." if len(chi.merged_categories) > 5 else ""))
        if not chi.valid:
            res.notes.append(chi.reason)
        else:
            res.statistic, res.p_value, res.effect_size = chi.statistic, chi.p_value, chi.cramers_v

    res.psi = psi.psi
    res.psi_band = _psi_band(psi.psi, cfg)
    res.chart["psi_bins"] = [{"bin": b, "reference": r, "new": n, "contribution": c}
                             for b, r, n, c in zip(psi.bins, psi.reference_share, psi.new_share, psi.contributions)]
    return res


# =====================================================================================
# Step 2: decide the status (after correction)
# =====================================================================================
def _decide(res: FeatureDriftResult, cfg: DriftConfig) -> None:
    if res.status == INSUFFICIENT:
        return
    p_used = res.adjusted_p_value
    big = res.psi is not None and res.psi >= cfg.psi_moderate
    psi_txt = f"PSI = {res.psi:.3f} ({res.psi_band} shift)" if res.psi is not None else "PSI n/a"
    corr = "Holm-adjusted p" if cfg.correction == "holm" else "p"

    if p_used is None:                        # test not valid (e.g. sparse chi-square table)
        res.status = INCONCLUSIVE
        res.explanation = (f"The {res.test} test could not be applied reliably ({res.notes[-1] if res.notes else ''}). "
                           f"{psi_txt}. Treat with caution.")
        return

    sig = p_used < cfg.alpha
    stat_txt = (f"{res.test}: " + (f"D = {res.statistic:.3f}" if res.feature_type == "numeric"
                                   else f"χ² = {res.statistic:.1f}, Cramér's V = {res.effect_size:.3f}")
                + f", {corr} {_p(p_used)}")
    if sig and big:
        res.status = DRIFT
        verdict = "Both statistical and practical evidence of drift."
    elif sig and not big:
        res.status = INCONCLUSIVE
        verdict = ("Statistically significant, but the shift is small in practical terms. With many rows, "
                   "even tiny harmless differences become significant.")
    elif not sig and big:
        res.status = INCONCLUSIVE
        verdict = ("The distribution looks noticeably different, but the test cannot rule out chance "
                   "(often because there are few rows).")
    else:
        res.status = NO_DRIFT
        verdict = "No significant change detected."

    detail = ""
    if res.feature_type == "numeric" and res.summary:
        mr, mn = res.summary["reference"]["mean"], res.summary["new"]["mean"]
        pct = f" ({(mn - mr) / abs(mr):+.1%})" if mr else ""
        detail = f"Mean {_num(mr)} → {_num(mn)}{pct}. "
        out = res.summary.get("new_outside_reference_range", 0)
        if out >= 0.01:
            detail += f"{out:.1%} of new values lie outside the reference range. "
    elif res.summary.get("largest_changes"):
        top = res.summary["largest_changes"][0]
        detail = f"Largest change: '{top['category']}' share {top['change']:+.1%}. "
        if res.summary.get("new_categories"):
            detail += f"New categories: {res.summary['new_categories'][:3]}. "

    miss = res.missing_rate_new - res.missing_rate_reference
    if abs(miss) >= cfg.missing_rate_change:
        detail += f"Missing values changed {res.missing_rate_reference:.1%} → {res.missing_rate_new:.1%}. "

    res.explanation = f"{detail}{stat_txt}; {psi_txt}. {verdict}"


# =====================================================================================
# Multivariate check: can a classifier tell reference rows from new rows?
# =====================================================================================
def domain_classifier_check(reference: pd.DataFrame, new: pd.DataFrame, kinds: dict[str, str],
                            cfg: DriftConfig) -> MultivariateResult:
    """
    Train a classifier to predict "is this row from the new data?". If it can't do
    better than chance (AUC ≈ 0.5), the joint distributions look alike. Catches changes
    in feature COMBINATIONS that per-feature tests miss. Cannot detect concept drift
    (it never looks at labels). Cross-validated AUC; equal-sized balanced samples.
    """
    feats = list(kinds)
    n = min(len(reference), len(new), cfg.multivariate_max_rows)
    if n < cfg.min_samples or not feats:
        return MultivariateResult(False, explanation="Not enough rows for the multivariate check.")
    rng = np.random.default_rng(cfg.random_seed)
    r = reference[feats].iloc[rng.choice(len(reference), n, replace=False)]
    w = new[feats].iloc[rng.choice(len(new), n, replace=False)]
    X = pd.concat([r, w], ignore_index=True)
    y = np.r_[np.zeros(n), np.ones(n)]
    num = [f for f in feats if kinds[f] == "numeric"]
    cat = [f for f in feats if kinds[f] == "categorical"]
    X[cat] = X[cat].astype(str)
    model = Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30), cat)])),
        ("clf", RandomForestClassifier(n_estimators=60, max_depth=6, min_samples_leaf=10,
                                       n_jobs=1, random_state=cfg.random_seed)),
    ])
    # Repeated CV: a single 5-fold estimate proved noisy (null AUC up to ~0.54 on one draw);
    # averaging 3 repeats x 5 folds steadies it.
    folds = max(2, min(5, n // 10))
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=3, random_state=cfg.random_seed)
    aucs = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    auc = float(np.mean(aucs))

    model.fit(X, y)
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    per_feature = {}
    for col, v in imp.items():
        base = col.split("__", 1)[1]
        orig = next((f for f in cat if base.startswith(f"{f}_")), base) if col.startswith("cat__") else base
        per_feature[orig] = per_feature.get(orig, 0.0) + float(v)
    top = sorted(per_feature.items(), key=lambda kv: -kv[1])[:5]

    distinguishable = auc >= cfg.multivariate_auc_threshold
    expl = (f"A classifier separated reference from new rows with cross-validated AUC = {auc:.3f} "
            f"(0.5 = indistinguishable). ")
    expl += (f"The datasets are distinguishable; most informative features: {', '.join(str(t[0]) for t in top[:3])}."
             if distinguishable else "The datasets are not meaningfully distinguishable.")
    return MultivariateResult(True, auc, float(np.std(aucs)), distinguishable,
                              [{"feature": k, "importance": v} for k, v in top], expl)


# =====================================================================================
# Main entry point
# =====================================================================================
def detect_drift(reference: pd.DataFrame, new: pd.DataFrame, features: list[str],
                 feature_types: dict[str, str] | None = None,
                 config: DriftConfig | None = None) -> DatasetDriftResult:
    cfg = config or DriftConfig()
    missing = [f for f in features if f not in reference.columns or f not in new.columns]
    if missing:
        raise ValueError(f"Features missing from the data: {missing}")
    kinds = {f: (feature_types or {}).get(f) or feature_kind(reference[f]) for f in features}

    results = [_test_feature(f, reference[f], new[f], kinds[f], cfg) for f in features]

    # Multiple-testing correction across every feature that produced a valid p-value
    tested = [r for r in results if r.p_value is not None]
    adjusted = holm_bonferroni([r.p_value for r in tested]) if cfg.correction == "holm" \
        else [r.p_value for r in tested]
    for r, adj in zip(tested, adjusted):
        r.adjusted_p_value = adj
    for r in results:
        _decide(r, cfg)

    n_tested = sum(r.status != INSUFFICIENT for r in results)
    n_drift = sum(r.status == DRIFT for r in results)
    n_inc = sum(r.status == INCONCLUSIVE for r in results)
    n_ins = sum(r.status == INSUFFICIENT for r in results)
    share = n_drift / n_tested if n_tested else 0.0

    mv = domain_classifier_check(reference, new, kinds, cfg) if cfg.multivariate_check \
        else MultivariateResult(False, explanation="Multivariate check disabled.")

    if n_tested == 0:
        status = INSUFFICIENT
        text = "No feature had enough data to test."
    elif share >= cfg.dataset_drift_share:
        status = "Dataset Drift"
        text = (f"{n_drift} of {n_tested} features ({share:.0%}) show drift, at or above the "
                f"{cfg.dataset_drift_share:.0%} dataset-drift threshold.")
    elif n_drift:
        status = "Partial Drift"
        text = (f"{n_drift} of {n_tested} features ({share:.0%}) show drift, below the "
                f"{cfg.dataset_drift_share:.0%} dataset-drift threshold.")
    elif n_inc or (mv.performed and mv.distinguishable):
        status = INCONCLUSIVE
        text = "No feature shows clear drift, but some evidence is mixed"
        text += f" ({n_inc} inconclusive feature(s))" if n_inc else ""
        text += "; the multivariate check can tell the datasets apart" if mv.distinguishable else ""
        text += "."
    else:
        status = NO_DRIFT
        text = f"None of the {n_tested} tested features shows significant drift."
    if n_ins:
        text += f" {n_ins} feature(s) had insufficient data."
    if mv.performed:
        text += f" Multivariate check: AUC = {mv.auc:.3f}."
    text += (" Note: drift in the inputs does not by itself prove the model's accuracy has dropped; "
             "that requires actual labels.")

    order = {DRIFT: 0, INCONCLUSIVE: 1, NO_DRIFT: 2, INSUFFICIENT: 3}
    chart = {"type": "feature_scores", "features": [
        {"feature": r.feature, "psi": r.psi, "adjusted_p_value": r.adjusted_p_value, "status": r.status}
        for r in sorted(results, key=lambda r: (order[r.status], -(r.psi or 0)))],
        "thresholds": {"psi_moderate": cfg.psi_moderate, "psi_major": cfg.psi_major}}

    return DatasetDriftResult(status, results, len(features), n_tested, n_drift, n_inc, n_ins,
                              share, mv, text, cfg.to_dict(), chart)
