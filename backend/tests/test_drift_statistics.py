"""Phase 4: statistical building blocks, checked against known values and scipy."""
import numpy as np
import pytest
from scipy import stats

from app.ml.drift_statistics import (
    OTHER, adaptive_psi_bins, chi_square_test, first_persistent_index, holm_bonferroni, ks_test,
    psi_categorical, psi_numeric,
)

rng = np.random.default_rng(123)
A = rng.normal(0, 1, 3000)
B = rng.normal(0, 1, 3000)
SHIFTED = rng.normal(0.6, 1, 3000)


# ------------------------------------------------------------------ KS
def test_ks_matches_scipy():
    res = ks_test(A, SHIFTED)
    ref = stats.ks_2samp(A, SHIFTED)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)


def test_ks_same_vs_shifted():
    assert ks_test(A, B).p_value > 0.05
    assert ks_test(A, SHIFTED).p_value < 1e-10
    assert ks_test(A, SHIFTED).statistic > 0.2


def test_ks_identical_and_disjoint():
    assert ks_test(A, A).statistic == 0.0
    assert ks_test(np.zeros(50), np.ones(50)).statistic == 1.0


# ------------------------------------------------------------------ PSI
def test_psi_hand_calculation():
    # reference 50/50 between two bins, new 80/20 -> PSI = (0.3)ln(1.6) + (-0.3)ln(0.4)
    ref = np.array([0] * 50 + [1] * 50)
    new = np.array([0] * 80 + [1] * 20)
    expected = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert psi_categorical(ref, new).psi == pytest.approx(expected, rel=1e-3)


def test_psi_identical_is_zero_and_contributions_sum():
    r = psi_numeric(A, A)
    assert r.psi == pytest.approx(0, abs=1e-12)
    r2 = psi_numeric(A, SHIFTED)
    assert sum(r2.contributions) == pytest.approx(r2.psi)
    assert sum(r2.reference_share) == pytest.approx(1) and sum(r2.new_share) == pytest.approx(1)


def test_psi_is_non_negative_and_grows_with_shift():
    none = psi_numeric(A, B).psi
    small = psi_numeric(A, rng.normal(0.2, 1, 3000)).psi      # PSI grows roughly with shift^2: ~0.04
    large = psi_numeric(A, SHIFTED).psi                        # 0.6 SD shift
    assert 0 <= none < small < large
    assert none < 0.02 and 0.02 < small < 0.1 and large > 0.25


def test_psi_reference_quantile_bins_are_roughly_equal():
    r = psi_numeric(A, B, bins=10)
    assert len(r.bins) == 10
    assert np.allclose(r.reference_share, 0.1, atol=0.01)


def test_psi_counts_values_outside_reference_range():
    r = psi_numeric(np.arange(100.0), np.full(100, 1000.0))
    assert r.new_share[-1] == pytest.approx(1.0, abs=1e-3)
    assert r.psi > 1


def test_psi_constant_reference_and_discrete_values():
    r = psi_numeric(np.ones(100), np.r_[np.ones(50), np.full(50, 2.0)])
    assert len(r.bins) == 2 and r.psi > 1
    hours = rng.integers(0, 3, 500).astype(float)            # few distinct values -> fewer bins
    assert len(psi_numeric(hours, hours[::-1]).bins) <= 3


def test_psi_new_category_is_captured():
    ref = np.array(["a"] * 50 + ["b"] * 50)
    new = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    r = psi_categorical(ref, new)
    assert "c" in r.bins and r.psi > 0.1
    assert all(isinstance(b, str) for b in r.bins)


def test_adaptive_bins():
    assert adaptive_psi_bins(5000, 5000) == 10
    assert adaptive_psi_bins(100, 5000) == 4
    assert adaptive_psi_bins(30, 30) == 2


# ------------------------------------------------------------------ Chi-square
def test_chi_square_matches_scipy():
    ref = np.array(["a"] * 300 + ["b"] * 200 + ["c"] * 100)
    new = np.array(["a"] * 200 + ["b"] * 250 + ["c"] * 150)
    res = chi_square_test(ref, new)
    table = np.array([[300, 200, 100], [200, 250, 150]])
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    assert res.statistic == pytest.approx(chi2) and res.p_value == pytest.approx(p) and res.dof == dof
    assert res.cramers_v == pytest.approx(np.sqrt(chi2 / 1200))


def test_chi_square_no_drift():
    cats = list("abcd")
    ref = rng.choice(cats, 2000, p=[.4, .3, .2, .1])
    new = rng.choice(cats, 2000, p=[.4, .3, .2, .1])
    assert chi_square_test(ref, new).p_value > 0.01


def test_chi_square_merges_rare_categories():
    ref = np.array(["a"] * 500 + ["b"] * 495 + ["x"] * 3 + ["y"] * 2)
    new = np.array(["a"] * 500 + ["b"] * 498 + ["z"] * 2)
    res = chi_square_test(ref, new)
    assert res.valid and OTHER in res.categories_tested
    assert set(res.merged_categories) >= {"x", "y", "z"}


def test_chi_square_single_category():
    res = chi_square_test(np.array(["a"] * 40), np.array(["a"] * 60))
    assert res.valid and res.p_value == 1.0


def test_chi_square_unreliable_table_is_flagged():
    # tiny samples: expected counts too small even after merging
    res = chi_square_test(np.array(["a", "b", "a"]), np.array(["b", "b", "a", "c"]))
    assert not res.valid and res.p_value is None and res.reason


# ------------------------------------------------------------------ Holm
def test_holm_textbook_example():
    assert holm_bonferroni([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_properties():
    p = list(rng.uniform(0, 0.2, 12))
    adj = holm_bonferroni(p)
    assert all(a >= b for a, b in zip(adj, p))                         # never smaller than raw
    assert all(a <= 1 for a in adj)
    order = np.argsort(p)
    assert all(np.diff(np.array(adj)[order]) >= -1e-15)                # monotone in raw p
    assert all(a <= min(1, x * len(p)) + 1e-15 for a, x in zip(adj, p))  # never worse than Bonferroni


def test_holm_edge_cases():
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.02]) == [0.02]
    assert holm_bonferroni([0.5, 0.9]) == [1.0, 1.0]
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, 1.5])


# ------------------------------------------------------------------ persistence
@pytest.mark.parametrize("flags,k,expected", [
    ([0, 1, 1, 0, 1, 1, 1, 1], 3, 6),
    ([1, 1, 1], 3, 2),
    ([1, 0, 1, 0, 1], 2, None),
    ([0, 1], 1, 1),
    ([], 2, None),
])
def test_first_persistent_index(flags, k, expected):
    assert first_persistent_index([bool(f) for f in flags], k) == expected


def test_persistence_validation():
    with pytest.raises(ValueError):
        first_persistent_index([True], 0)
