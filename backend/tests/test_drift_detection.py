"""Phase 4: feature decisions, dataset assessment, edge cases and the injected-drift ground truth."""
import json

import numpy as np
import pandas as pd
import pytest

from app.ml.drift_detection import (
    DRIFT, INCONCLUSIVE, INSUFFICIENT, NO_DRIFT, DriftConfig, detect_drift, domain_classifier_check,
)
from app.ml.synthetic_data import TASKS, generate_dataset

FAST = DriftConfig(multivariate_check=False)
CLF = TASKS["classification"]


def run(ref, new, features=None, **cfg):
    return detect_drift(ref, new, features or list(ref.columns), config=DriftConfig(**{"multivariate_check": False, **cfg}))


def by_name(res):
    return {f.feature: f for f in res.features}


# ------------------------------------------------------------------ ground truth on synthetic scenarios
@pytest.fixture(scope="module")
def credit():
    return {s: generate_dataset("classification", 2000, 50 + i, s)
            for i, s in enumerate(["stable", "covariate_drift", "concept_drift"])} | {
        "reference": generate_dataset("classification", 2000, 49)}


def test_stable_data_has_no_drift(credit):
    res = detect_drift(credit["reference"], credit["stable"], CLF.features, config=FAST)
    assert res.status == NO_DRIFT and res.n_drifted == 0


def test_covariate_drift_flags_shifted_features_only(credit):
    res = detect_drift(credit["reference"], credit["covariate_drift"], CLF.features, config=FAST)
    f = by_name(res)
    assert f["annual_income"].status == DRIFT and f["credit_score"].status == DRIFT
    for untouched in ["age", "loan_amount", "region"]:          # never shifted by the generator
        assert f[untouched].status == NO_DRIFT, untouched
    assert res.status in {"Partial Drift", "Dataset Drift"}


def test_concept_drift_is_invisible_to_input_tests(credit):
    """P(X) unchanged -> no input-based test should fire. Labels are needed (Phase 5)."""
    res = detect_drift(credit["reference"], credit["concept_drift"], CLF.features, config=FAST)
    assert res.n_drifted == 0


def test_regression_heat_wave_detected():
    ref = generate_dataset("regression", 2000, 1)
    new = generate_dataset("regression", 2000, 2, "covariate_drift")
    f = by_name(detect_drift(ref, new, TASKS["regression"].features, config=FAST))
    assert f["temperature_c"].status == DRIFT and f["temperature_c"].psi_band == "major"
    assert f["humidity_pct"].status == NO_DRIFT and f["hour"].status == NO_DRIFT


# ------------------------------------------------------------------ decision matrix
def test_significant_but_tiny_shift_is_inconclusive():
    r = np.random.default_rng(0)
    ref = pd.DataFrame({"x": r.normal(0, 1, 40000)})
    new = pd.DataFrame({"x": r.normal(0.06, 1, 40000)})    # tiny shift, huge n -> significant
    f = run(ref, new).features[0]
    assert f.adjusted_p_value < 0.05 and f.psi < 0.1 and f.status == INCONCLUSIVE
    assert "small in practical terms" in f.explanation


def test_big_shift_small_sample_can_be_inconclusive():
    ref = pd.DataFrame({"c": ["a"] * 20 + ["b"] * 20})
    new = pd.DataFrame({"c": ["a"] * 28 + ["b"] * 12})
    f = run(ref, new).features[0]
    assert f.psi >= 0.1 and f.adjusted_p_value >= 0.05 and f.status == INCONCLUSIVE


def test_clear_drift_detected():
    r = np.random.default_rng(1)
    f = run(pd.DataFrame({"x": r.normal(0, 1, 1000)}), pd.DataFrame({"x": r.normal(1, 1, 1000)})).features[0]
    assert f.status == DRIFT and f.psi_band == "major" and "Both statistical and practical" in f.explanation


def test_insufficient_data():
    ref = pd.DataFrame({"x": np.arange(100.0)})
    new = pd.DataFrame({"x": [1.0, 2.0, np.nan, np.nan]})
    res = run(ref, new)
    f = res.features[0]
    assert f.status == INSUFFICIENT and f.p_value is None and f.n_new == 2
    assert res.status == INSUFFICIENT


def test_insufficient_features_excluded_from_holm_family():
    r = np.random.default_rng(2)
    ref = pd.DataFrame({"x": r.normal(size=500), "tiny": np.r_[np.arange(10.0), [np.nan] * 490]})
    new = pd.DataFrame({"x": r.normal(size=500), "tiny": np.r_[np.arange(10.0), [np.nan] * 490]})
    f = by_name(run(ref, new))
    assert f["tiny"].status == INSUFFICIENT
    assert f["x"].adjusted_p_value == pytest.approx(f["x"].p_value)   # family of size 1


def test_holm_vs_no_correction():
    r = np.random.default_rng(3)
    cols = {f"f{i}": r.normal(size=300) for i in range(8)}
    cols2 = {f"f{i}": r.normal(size=300) for i in range(8)}
    holm = run(pd.DataFrame(cols), pd.DataFrame(cols2))
    raw = run(pd.DataFrame(cols), pd.DataFrame(cols2), correction="none")
    for h, n in zip(holm.features, raw.features):
        assert h.adjusted_p_value >= n.adjusted_p_value
        assert n.adjusted_p_value == n.p_value


def test_sparse_categorical_marked_inconclusive():
    ref = pd.DataFrame({"c": [f"v{i}" for i in range(40)]})     # 40 unique values, 1 each
    new = pd.DataFrame({"c": [f"w{i}" for i in range(40)]})
    f = run(ref, new).features[0]
    assert f.test == "Chi-square" and f.status in {INCONCLUSIVE, DRIFT}
    assert f.notes


def test_missing_values_are_reported_not_imputed():
    r = np.random.default_rng(4)
    x = r.normal(size=1000)
    ref = pd.DataFrame({"x": x})
    new = pd.DataFrame({"x": np.where(r.random(1000) < 0.2, np.nan, r.normal(size=1000))})
    f = run(ref, new).features[0]
    assert f.n_new < 1000 and f.missing_rate_new > 0.15 and f.missing_rate_reference == 0
    assert "Missing values changed" in f.explanation


def test_new_category_mentioned():
    ref = pd.DataFrame({"c": ["a"] * 300 + ["b"] * 300})
    new = pd.DataFrame({"c": ["a"] * 200 + ["b"] * 200 + ["c"] * 200})
    f = run(ref, new).features[0]
    assert f.status == DRIFT and f.summary["new_categories"] == ["c"] and "New categories" in f.explanation


def test_constant_feature_identical():
    f = run(pd.DataFrame({"k": np.ones(100)}), pd.DataFrame({"k": np.ones(100)})).features[0]
    assert f.status == NO_DRIFT and f.psi == pytest.approx(0, abs=1e-9)


def test_boolean_feature_treated_as_categorical():
    f = run(pd.DataFrame({"b": [True, False] * 100}), pd.DataFrame({"b": [True] * 150 + [False] * 50})).features[0]
    assert f.feature_type == "categorical" and f.test == "Chi-square"


def test_feature_types_can_be_supplied():
    ref = pd.DataFrame({"code": np.tile([1, 2, 3], 100)})
    res = detect_drift(ref, ref.copy(), ["code"], {"code": "categorical"}, FAST)
    assert res.features[0].test == "Chi-square"


def test_unknown_feature_raises():
    with pytest.raises(ValueError):
        detect_drift(pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1]}), ["b"], config=FAST)


# ------------------------------------------------------------------ dataset level
def test_dataset_drift_vs_partial_drift():
    r = np.random.default_rng(5)
    ref = pd.DataFrame({k: r.normal(size=800) for k in "abcd"})
    one = ref.assign(a=r.normal(2, 1, 800))
    many = ref.assign(a=r.normal(2, 1, 800), b=r.normal(2, 1, 800))
    assert run(ref, one).status == "Partial Drift"                 # 1/4 = 25 % < 30 %
    assert run(ref, many).status == "Dataset Drift"                # 2/4 = 50 %
    assert run(ref, one, dataset_drift_share=0.2).status == "Dataset Drift"


def test_result_is_json_serialisable_and_has_charts(credit):
    res = detect_drift(credit["reference"], credit["covariate_drift"], CLF.features, config=FAST)
    d = json.loads(json.dumps(res.to_dict()))
    assert d["drifted_features"] == res.drifted_features
    num = by_name(res)["annual_income"].chart
    assert num["type"] == "histogram" and len(num["bins"]) == 20
    assert sum(b["reference"] for b in num["bins"]) == pytest.approx(1)
    cat = by_name(res)["employment_type"].chart
    assert cat["type"] == "bar" and {c["category"] for c in cat["categories"]} >= {"salaried", "contract"}
    assert res.chart["features"][0]["status"] == DRIFT              # drifted features listed first


def test_explanations_mention_label_limitation(credit):
    res = detect_drift(credit["reference"], credit["stable"], CLF.features, config=FAST)
    assert "requires actual labels" in res.explanation


def test_reproducible(credit):
    cfg = DriftConfig(random_seed=1)
    a = detect_drift(credit["reference"], credit["covariate_drift"], CLF.features, config=cfg).to_dict()
    b = detect_drift(credit["reference"], credit["covariate_drift"], CLF.features, config=cfg).to_dict()
    assert a == b


# ------------------------------------------------------------------ multivariate
def test_domain_classifier_no_drift_vs_drift(credit):
    kinds = {f: ("categorical" if f in CLF.categorical_features else "numeric") for f in CLF.features}
    same = domain_classifier_check(credit["reference"], credit["stable"], kinds, DriftConfig())
    diff = domain_classifier_check(credit["reference"], credit["covariate_drift"], kinds, DriftConfig())
    assert same.auc < 0.55 and not same.distinguishable
    assert diff.auc > 0.6 and diff.distinguishable
    assert diff.top_features[0]["feature"] in {"annual_income", "credit_score", "debt_to_income"}


def test_domain_classifier_detects_joint_change_missed_by_marginals():
    """Same marginal distributions, different correlation: per-feature tests can't see it."""
    r = np.random.default_rng(6)
    x = r.normal(size=3000)
    ref = pd.DataFrame({"x": x, "y": x + r.normal(0, 0.3, 3000)})     # strongly correlated
    x2 = r.normal(size=3000)
    new = pd.DataFrame({"x": x2, "y": -x2 + r.normal(0, 0.3, 3000)})  # anti-correlated
    res = detect_drift(ref, new, ["x", "y"], config=DriftConfig())
    assert res.n_drifted == 0
    assert res.multivariate.distinguishable and res.status == INCONCLUSIVE


# ------------------------------------------------------------------ config validation
@pytest.mark.parametrize("bad", [
    {"alpha": 0}, {"alpha": 1.2}, {"psi_moderate": 0.3, "psi_major": 0.2}, {"correction": "bonf"},
    {"min_samples": 1}, {"persistence_windows": 0}, {"dataset_drift_share": 0},
])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        DriftConfig(**bad)
