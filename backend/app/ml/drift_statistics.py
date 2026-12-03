"""
Statistical building blocks for drift detection (pure functions, no decisions).

    ks_test             two-sample Kolmogorov-Smirnov test      (numeric features)
    chi_square_test     chi-square test of homogeneity          (categorical features)
    psi_numeric         Population Stability Index, binned      (numeric features)
    psi_categorical     Population Stability Index, by category (categorical features)
    holm_bonferroni     multiple-testing correction for a family of p-values

Decisions ("is this drift?") are made in drift_detection.py, which combines these.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

OTHER = "__other__"


# =====================================================================================
# Kolmogorov-Smirnov
# =====================================================================================
@dataclass
class KSResult:
    statistic: float      # D = largest vertical gap between the two cumulative distributions (0..1)
    p_value: float


def ks_test(reference: np.ndarray, new: np.ndarray) -> KSResult:
    """
    H0: both samples come from the same continuous distribution.
    D is also an effect size: 0 = identical, 1 = completely separated.
    Note: with many tied values (integers, rounded data) the test becomes conservative
    (p-values too large), so it under- rather than over-reports drift.
    """
    res = stats.ks_2samp(np.asarray(reference, dtype=float), np.asarray(new, dtype=float), method="auto")
    return KSResult(float(res.statistic), float(res.pvalue))


# =====================================================================================
# Chi-square test of homogeneity
# =====================================================================================
@dataclass
class ChiSquareResult:
    statistic: float | None
    p_value: float | None
    dof: int | None
    cramers_v: float | None             # effect size, 0..1
    categories_tested: list[str] = field(default_factory=list)
    merged_categories: list[str] = field(default_factory=list)
    valid: bool = True
    reason: str | None = None


def chi_square_test(reference: np.ndarray, new: np.ndarray, min_expected: float = 5.0) -> ChiSquareResult:
    """
    H0: category proportions are the same in both samples.

    The chi-square approximation is unreliable when expected counts are small.
    Rare categories are therefore merged into "__other__" first; then Cochran's rule
    is checked (no expected count < 1 and at most 20 % below `min_expected`).
    If it still fails, the result is marked invalid rather than reported as if trustworthy.
    """
    ref = np.asarray(reference, dtype=object).astype(str)
    nw = np.asarray(new, dtype=object).astype(str)
    cats = sorted(set(ref.tolist()) | set(nw.tolist()))
    groups = {c: [float(np.sum(ref == c)), float(np.sum(nw == c))] for c in cats}
    n_ref, n_new = float(len(ref)), float(len(nw))

    # For both expected cells of a category to reach `min_expected`, its total count must be
    # at least min_expected * N / min(n_ref, n_new). Merge the smallest category into
    # "__other__" one at a time until every group is large enough (or only 2 remain).
    needed = min_expected * (n_ref + n_new) / min(n_ref, n_new)
    merged: list[str] = []
    while len(groups) > 2:
        smallest = min((c for c in groups if c != OTHER), key=lambda c: sum(groups[c]), default=None)
        too_small = [c for c in groups if sum(groups[c]) < needed]
        if smallest is None or not too_small:
            break
        counts = groups.pop(smallest)
        merged.append(smallest)
        other = groups.setdefault(OTHER, [0.0, 0.0])
        other[0] += counts[0]
        other[1] += counts[1]
    cats_t = list(groups)
    ref_t = np.array([groups[c][0] for c in cats_t])
    new_t = np.array([groups[c][1] for c in cats_t])

    if len(cats_t) < 2:
        # Only one category on both sides: proportions are trivially identical.
        return ChiSquareResult(0.0, 1.0, 0, 0.0, cats_t, merged, True,
                               "only one category present; distributions are identical")

    table = np.vstack([ref_t, new_t])
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    if expected.min() < 1 or (expected < min_expected).mean() > 0.2:
        return ChiSquareResult(None, None, None, None, cats_t, merged, False,
                               "too few observations per category for a reliable chi-square test")

    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    v = float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))
    return ChiSquareResult(float(chi2), float(p), int(dof), v, cats_t, merged)


# =====================================================================================
# Population Stability Index
# =====================================================================================
@dataclass
class PSIResult:
    psi: float
    bins: list[str]                 # human-readable bin / category labels
    reference_share: list[float]
    new_share: list[float]
    contributions: list[float]      # per-bin terms; they sum to psi


def _psi_from_counts(ref_counts: np.ndarray, new_counts: np.ndarray, eps: float):
    """
    PSI = sum( (new% - ref%) * ln(new% / ref%) ).
    Empty bins would give ln(0); they are floored at `eps` and shares re-normalised.
    """
    r = np.maximum(ref_counts / ref_counts.sum(), eps)
    n = np.maximum(new_counts / new_counts.sum(), eps)
    r, n = r / r.sum(), n / n.sum()
    terms = (n - r) * np.log(n / r)
    return float(terms.sum()), r, n, terms


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def psi_numeric(reference: np.ndarray, new: np.ndarray, bins: int = 10, eps: float = 1e-4) -> PSIResult:
    """
    Bins are reference quantiles (each holds ~equal reference share), so the index
    measures change relative to how the reference data is spread. The outer bins are
    open-ended, so new values below/above the reference range are counted, not lost.
    Duplicate quantiles (discrete data) are merged, so there may be fewer bins.
    """
    ref = np.asarray(reference, dtype=float)
    nw = np.asarray(new, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1] if len(edges) > 2 else edges[:1]   # constant reference -> split at its value
    ref_counts = np.bincount(np.digitize(ref, inner, right=True), minlength=len(inner) + 1).astype(float)
    new_counts = np.bincount(np.digitize(nw, inner, right=True), minlength=len(inner) + 1).astype(float)
    psi, r, n, terms = _psi_from_counts(ref_counts, new_counts, eps)

    labels = [f"≤ {_fmt(inner[0])}"]
    labels += [f"{_fmt(a)} – {_fmt(b)}" for a, b in zip(inner[:-1], inner[1:])]
    labels += [f"> {_fmt(inner[-1])}"]
    return PSIResult(psi, labels, r.tolist(), n.tolist(), terms.tolist())


def psi_categorical(reference: np.ndarray, new: np.ndarray, eps: float = 1e-4) -> PSIResult:
    ref = np.asarray(reference, dtype=object).astype(str)
    nw = np.asarray(new, dtype=object).astype(str)
    cats = sorted(set(ref.tolist()) | set(nw.tolist()))
    ref_counts = np.array([np.sum(ref == c) for c in cats], dtype=float)
    new_counts = np.array([np.sum(nw == c) for c in cats], dtype=float)
    psi, r, n, terms = _psi_from_counts(ref_counts, new_counts, eps)
    return PSIResult(psi, cats, r.tolist(), n.tolist(), terms.tolist())


def adaptive_psi_bins(n_ref: int, n_new: int, max_bins: int = 10, min_per_bin: int = 25) -> int:
    """
    PSI is biased upwards in small samples: with no real drift its expected value is
    roughly (bins - 1) * (1/n_ref + 1/n_new). Using fewer bins for small samples keeps
    that noise floor well below the 0.1 "moderate" threshold. ~25 observations per bin.
    """
    return int(max(2, min(max_bins, min(n_ref, n_new) // min_per_bin)))


# =====================================================================================
# Holm-Bonferroni correction
# =====================================================================================
def holm_bonferroni(p_values: list[float]) -> list[float]:
    """
    Adjusted p-values controlling the family-wise error rate (FWER): the probability
    of even ONE false alarm across all tests stays <= alpha.

    Steps: sort p ascending; multiply the i-th smallest (i = 0..m-1) by (m - i);
    enforce that adjusted values never decrease; cap at 1; return in original order.
    Uniformly more powerful than plain Bonferroni (which multiplies all by m).
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    if np.any((p < 0) | (p > 1) | np.isnan(p)):
        raise ValueError("p-values must be in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def first_persistent_index(flags: list[bool], persistence: int) -> int | None:
    """
    Index of the window at which drift has been flagged in `persistence` consecutive
    windows (the window that completes the run), or None. Used by the research framework
    so that one isolated alarm does not trigger retraining.
    """
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= persistence:
            return i
    return None
