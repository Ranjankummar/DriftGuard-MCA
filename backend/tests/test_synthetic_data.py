"""Phase 2: the synthetic generator is reproducible and injects exactly the drift requested."""
import numpy as np
import pandas as pd
import pytest

from app.ml.synthetic_data import SCENARIOS, TASKS, drift_weights, generate_dataset, generate_stream


@pytest.mark.parametrize("task", list(TASKS))
def test_same_seed_gives_identical_data(task):
    pd.testing.assert_frame_equal(generate_dataset(task, 500, 7), generate_dataset(task, 500, 7))


@pytest.mark.parametrize("task", list(TASKS))
def test_different_seed_gives_different_data(task):
    assert not generate_dataset(task, 500, 7).equals(generate_dataset(task, 500, 8))


@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_schema_and_clean_values(task, scenario):
    spec = TASKS[task]
    df = generate_dataset(task, 300, 1, scenario)
    assert list(df.columns) == spec.features + [spec.target]
    assert len(df) == 300
    assert not df.isna().any().any()
    assert np.isfinite(df[spec.numeric_features].to_numpy(dtype=float)).all()


def test_credit_target_is_binary_with_both_classes():
    y = generate_dataset("classification", 2000, 3)["default"]
    assert set(y.unique()) == {0, 1}
    assert 0.15 < y.mean() < 0.5


def test_covariate_drift_changes_inputs_but_not_unrelated_feature():
    base = generate_dataset("classification", 20000, 11, "stable")
    drift = generate_dataset("classification", 20000, 11, "covariate_drift")
    assert drift["annual_income"].median() < 0.9 * base["annual_income"].median()
    assert drift["credit_score"].mean() < base["credit_score"].mean() - 15
    # region is deliberately NOT shifted
    share = lambda d: d["region"].value_counts(normalize=True).sort_index()  # noqa: E731
    assert np.allclose(share(base), share(drift), atol=0.02)


def test_concept_drift_keeps_inputs_but_changes_label_relationship():
    base = generate_dataset("classification", 20000, 12, "stable")
    drift = generate_dataset("classification", 20000, 12, "concept_drift")
    # identical seed + unchanged P(X): the feature columns are exactly the same
    features = TASKS["classification"].features
    pd.testing.assert_frame_equal(base[features], drift[features])
    # ...but the relationship between debt and default is stronger after concept drift
    corr = lambda d: d["debt_to_income"].corr(d["default"])  # noqa: E731
    assert corr(drift) > corr(base) + 0.05


def test_regression_covariate_drift_shifts_temperature():
    base = generate_dataset("regression", 10000, 5, "stable")
    drift = generate_dataset("regression", 10000, 5, "covariate_drift")
    assert drift["temperature_c"].mean() - base["temperature_c"].mean() > 6


@pytest.mark.parametrize("pattern,kwargs,expected", [
    ("stable", {}, [0, 0, 0, 0, 0, 0]),
    ("sudden", {"start": 2}, [0, 0, 1, 1, 1, 1]),
    ("gradual", {"start": 1, "transition": 4}, [0, 0.25, 0.5, 0.75, 1, 1]),
    ("repeated", {"start": 1, "period": 2}, [0, 1, 1, 0, 0, 1]),
])
def test_drift_weight_patterns(pattern, kwargs, expected):
    assert np.allclose(drift_weights(6, pattern, **kwargs), expected)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        generate_dataset("classification", 10, 1, "no_such_scenario")
    with pytest.raises(ValueError):
        generate_dataset("clustering", 10, 1)
    with pytest.raises(ValueError):
        drift_weights(5, "sudden", start=9)


def test_stream_structure_and_ground_truth():
    stream, truth = generate_stream("classification", 6, 100, seed=4, pattern="sudden", start=3)
    assert len(stream) == 600
    assert stream["window"].is_monotonic_increasing
    assert list(truth["is_drifted"]) == [False, False, False, True, True, True]
    # ground truth is kept OUT of the data stream
    assert "drift_weight" not in stream.columns and "is_drifted" not in stream.columns
    before = stream[stream.window < 3]["annual_income"].median()
    after = stream[stream.window >= 3]["annual_income"].median()
    assert after < before


def test_stream_is_reproducible():
    a = generate_stream("regression", 4, 50, seed=9, pattern="gradual", start=1, transition=2)
    b = generate_stream("regression", 4, 50, seed=9, pattern="gradual", start=1, transition=2)
    pd.testing.assert_frame_equal(a[0], b[0])
