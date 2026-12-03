"""Phase 7: leak-free retraining, fair comparison and the scenario outcomes."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from app.ml.model_comparison import (
    DO_NOT_REPLACE, INCONCLUSIVE_DECISION, RECOMMEND, ComparisonConfig, compare_models, paired_bootstrap,
)
from app.ml.model_loader import inspect_model
from app.ml.preprocessing import feature_kinds
from app.ml.retraining import (
    RetrainingConfig, RetrainingError, leakage_checks, split_for_retraining, train_candidate,
)
from app.ml.synthetic_data import TASKS, generate_dataset

CLF, REG = TASKS["classification"], TASKS["regression"]
QUICK = RetrainingConfig(standard_algorithms=False)          # current architecture only: fast


# ------------------------------------------------------------------ splitting
def test_random_split_sizes_and_disjoint():
    ref, new = generate_dataset("classification", 1000, 1), generate_dataset("classification", 1000, 2)
    s = split_for_retraining(ref, new, "default", "classification", RetrainingConfig())
    assert (len(s.train_new), len(s.validation_new), len(s.test)) == (500, 200, 300)
    assert (len(s.reference_train), len(s.reference_check)) == (800, 200)
    assert not set(s.test.index) & (set(s.train_new.index) | set(s.validation_new.index))
    assert abs(s.test["default"].mean() - new["default"].mean()) < 0.02            # stratified


def test_chronological_split_uses_newest_rows_for_test():
    new = generate_dataset("classification", 1000, 3).assign(day=np.arange(1000))
    shuffled = new.sample(frac=1, random_state=0)                                   # file order != time order
    cfg = RetrainingConfig(split_method="chronological", time_column="day")
    s = split_for_retraining(generate_dataset("classification", 500, 4), shuffled, "default", "classification", cfg)
    assert s.train_new["day"].max() < s.validation_new["day"].min() <= s.validation_new["day"].max() < s.test["day"].min()
    assert s.test["day"].min() == 700
    checks = {c["check"]: c["passed"] for c in leakage_checks(s, CLF.features, "default", cfg)}
    assert checks["all training/validation rows are older than all test rows"]


def test_chronological_split_by_row_order_and_dates():
    new = generate_dataset("regression", 600, 5).assign(ts=pd.date_range("2026-01-01", periods=600, freq="h").astype(str))
    cfg = RetrainingConfig(split_method="chronological", time_column="ts")
    s = split_for_retraining(new.head(0), new.iloc[::-1], "energy_kwh", "regression", cfg)
    assert s.test["ts"].min() > s.train_new["ts"].max()


def test_unlabelled_rows_are_dropped_and_counted():
    new = generate_dataset("classification", 800, 6).astype({"default": float})
    new.loc[:99, "default"] = np.nan
    s = split_for_retraining(generate_dataset("classification", 300, 7), new, "default", "classification",
                             RetrainingConfig())
    assert s.dropped_unlabelled["new"] == 100
    assert len(s.train_new) + len(s.validation_new) + len(s.test) == 700


def test_too_little_data_is_refused():
    with pytest.raises(RetrainingError, match="Collect more labelled data"):
        split_for_retraining(generate_dataset("classification", 100, 1), generate_dataset("classification", 200, 2),
                             "default", "classification", RetrainingConfig())


def test_bad_time_column_refused():
    new = generate_dataset("classification", 1000, 8)
    with pytest.raises(RetrainingError, match="not found"):
        split_for_retraining(new, new, "default", "classification",
                             RetrainingConfig(split_method="chronological", time_column="nope"))


@pytest.mark.parametrize("bad", [{"split_method": "kfold"}, {"test_fraction": 0.6, "validation_fraction": 0.4},
                                 {"data_strategies": ("all",)}, {"data_strategies": ()},
                                 {"include_current_architecture": False, "standard_algorithms": False}])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        RetrainingConfig(**bad)


# ------------------------------------------------------------------ retraining behaviour
@pytest.fixture(scope="module")
def clf_setup(clf_pipeline):
    info, _ = inspect_model(clf_pipeline)
    ref = generate_dataset("classification", 1500, 40)
    return clf_pipeline, info, ref, feature_kinds(ref, CLF.features)


def test_concept_drift_candidate_is_recommended(clf_setup):
    model, info, ref, kinds = clf_setup
    new = generate_dataset("classification", 3000, 41, "concept_drift")
    r = train_candidate(model, info, ref, new, CLF.features, kinds, "default", RetrainingConfig(), "credit")
    assert r.comparison.decision == RECOMMEND
    assert r.chosen_data_strategy == "new_only"                         # the old concept no longer applies
    assert all(c["passed"] for c in r.leakage_checks)
    assert r.comparison.requires_approval
    assert r.candidate_metadata["status"] == "candidate" and r.candidate_metadata["parent_model"] == "credit"


def test_stable_data_candidate_is_not_recommended(clf_setup):
    model, info, ref, kinds = clf_setup
    new = generate_dataset("classification", 2000, 42)
    r = train_candidate(model, info, ref, new, CLF.features, kinds, "default", QUICK)
    assert r.comparison.decision in {DO_NOT_REPLACE, INCONCLUSIVE_DECISION}


def test_existing_model_is_not_modified(clf_setup):
    model, info, ref, kinds = clf_setup
    X = generate_dataset("classification", 200, 43)[CLF.features]
    before = model.predict_proba(X)
    train_candidate(model, info, ref, generate_dataset("classification", 1500, 44, "concept_drift"),
                    CLF.features, kinds, "default", QUICK)
    np.testing.assert_array_equal(before, model.predict_proba(X))


def test_selection_never_uses_test_rows(clf_setup, monkeypatch):
    """Spy on every fit: no fitted row may come from the test set."""
    import app.ml.retraining as rt
    model, info, ref, kinds = clf_setup
    new = generate_dataset("classification", 1500, 45, "concept_drift").assign(row_id=lambda d: np.arange(len(d)))
    feats = CLF.features
    seen = []
    real_clone = rt.clone

    def spy_clone(est):
        c = real_clone(est)
        orig = c.fit
        def fit(X, y, **kw):
            seen.append(set(X.index))
            return orig(X, y, **kw)
        c.fit = fit
        return c

    monkeypatch.setattr(rt, "clone", spy_clone)
    cfg = RetrainingConfig(standard_algorithms=False, data_strategies=("new_only",))
    split = split_for_retraining(ref, new, "default", "classification", cfg)
    train_candidate(model, info, ref, new, feats, kinds, "default", cfg)
    test_ids = set(split.test.index)
    assert seen and all(not (s & test_ids) for s in seen)


def test_regression_heat_wave_candidate(reg_pipeline):
    info, _ = inspect_model(reg_pipeline)
    ref = generate_dataset("regression", 1500, 50)
    new = generate_dataset("regression", 2000, 51, "covariate_drift")
    r = train_candidate(reg_pipeline, info, ref, new, REG.features, feature_kinds(ref, REG.features),
                        "energy_kwh", QUICK)
    assert r.comparison.decision == RECOMMEND
    names = {m["metric"] for m in r.comparison.metric_changes}
    assert names == {"mae", "rmse", "r2"}                               # regression metrics only
    json.dumps(r.to_dict(), default=str)


def test_duplicate_standard_candidate_skipped(reg_pipeline):
    from sklearn.base import clone
    from app.ml.baseline_training import build_preprocessor, candidate_estimators
    from app.ml.retraining import candidate_pipelines
    from sklearn.pipeline import Pipeline
    rf = candidate_estimators("regression", 42)["random_forest"]
    model = Pipeline([("preprocess", build_preprocessor(REG.numeric_features, REG.categorical_features)),
                      ("model", clone(rf))]).fit(*(lambda d: (d[REG.features], d["energy_kwh"]))(generate_dataset("regression", 300, 1)))
    info, _ = inspect_model(model)
    names = candidate_pipelines(model, info, {f: "numeric" for f in REG.numeric_features} |
                                {f: "categorical" for f in REG.categorical_features}, RetrainingConfig())
    assert "random_forest" not in names and any(n.startswith("current architecture") for n in names)


# ------------------------------------------------------------------ comparison
def test_paired_bootstrap_identical_models():
    y = np.random.default_rng(0).integers(0, 2, 500)
    bs = paired_bootstrap("classification", y, y, y, 200)
    assert bs["observed_improvement"] == 0 and bs["ci_low"] == bs["ci_high"] == 0


def test_comparison_rejects_worse_candidate(clf_pipeline):
    df = generate_dataset("classification", 1500, 60)
    X, y = df[CLF.features], df["default"]
    dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
    res = compare_models(clf_pipeline, dummy, X, y, "classification", [0, 1])
    assert res.decision == DO_NOT_REPLACE and res.requires_approval


def test_comparison_criteria_and_secondary_guard():
    r = np.random.default_rng(1)
    X = pd.DataFrame({"x": r.normal(size=2000)})
    y = 3 * X["x"] + r.normal(0, 1, 2000)
    from sklearn.linear_model import LinearRegression
    exact = LinearRegression().fit(X, y)
    mean_model = DummyRegressor().fit(X, y)
    res = compare_models(mean_model, exact, X, y, "regression")
    assert res.decision == RECOMMEND and [c["passed"] for c in res.criteria] == [True, True, True]
    strict = compare_models(mean_model, exact, X, y, "regression", config=ComparisonConfig(min_relative_improvement=5.0))
    assert strict.decision == INCONCLUSIVE_DECISION


def test_backward_compatibility_warning():
    r = np.random.default_rng(2)
    X_new = pd.DataFrame({"x": r.normal(size=1000)})
    y_new = -2 * X_new["x"] + r.normal(0, 0.5, 1000)          # new concept
    X_old = pd.DataFrame({"x": r.normal(size=300)})
    y_old = 2 * X_old["x"] + r.normal(0, 0.5, 300)            # old concept
    from sklearn.linear_model import LinearRegression
    old_model, new_model = LinearRegression().fit(X_old, y_old), LinearRegression().fit(X_new, y_new)
    res = compare_models(old_model, new_model, X_new, y_new, "regression", X_reference_check=X_old,
                         y_reference_check=y_old)
    assert res.decision == RECOMMEND
    assert res.backward_compatibility["relative_improvement"] < -0.1 and res.warnings
