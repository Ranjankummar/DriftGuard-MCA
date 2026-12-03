"""Phase 2: baseline training is leak-free, reproducible and saves a loadable pipeline."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from app.ml.baseline_training import build_metadata, save_model, split_data, train_baseline
from app.ml.performance_evaluation import classification_metrics, regression_metrics
from app.ml.synthetic_data import TASKS, generate_dataset


def _train(task, n=1200, seed=0):
    spec = TASKS[task]
    df = generate_dataset(task, n, seed)
    res = train_baseline(df, target=spec.target, task_type=task, numeric=spec.numeric_features,
                         categorical=spec.categorical_features, seed=seed)
    return spec, df, res


@pytest.fixture(scope="module")
def clf():
    return _train("classification")


@pytest.fixture(scope="module")
def reg():
    return _train("regression")


def test_split_sizes_and_no_overlap():
    df = generate_dataset("classification", 1000, 1)
    s = split_data(df, "default", "classification", seed=1)
    assert (len(s.train), len(s.validation), len(s.test)) == (600, 200, 200)
    idx = [set(part.index) for part in (s.train, s.validation, s.test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert len(idx[0] | idx[1] | idx[2]) == 1000


def test_split_is_stratified():
    df = generate_dataset("classification", 2000, 2)
    s = split_data(df, "default", "classification", seed=2)
    rates = [p["default"].mean() for p in (s.train, s.validation, s.test)]
    assert max(rates) - min(rates) < 0.02


def test_invalid_split_sizes_rejected():
    df = generate_dataset("classification", 100, 1)
    with pytest.raises(ValueError):
        split_data(df, "default", "classification", seed=1, val_size=0.5, test_size=0.5)


def test_missing_columns_rejected():
    df = generate_dataset("classification", 200, 1).drop(columns=["region"])
    spec = TASKS["classification"]
    with pytest.raises(ValueError, match="region"):
        train_baseline(df, target=spec.target, task_type="classification",
                       numeric=spec.numeric_features, categorical=spec.categorical_features)


def test_classifier_selects_from_candidates_and_learns_something(clf):
    _, _, res = clf
    assert res.selected_algorithm in {r["algorithm"] for r in res.selection_table}
    assert len(res.selection_table) == 3
    majority = max(res.splits.test["default"].mean(), 1 - res.splits.test["default"].mean())
    assert res.test_metrics["accuracy"] > majority     # better than always guessing the majority class
    assert res.test_metrics["roc_auc"] > 0.7


def test_regressor_beats_mean_prediction(reg):
    _, _, res = reg
    assert res.test_metrics["r2"] > 0.5
    assert "accuracy" not in res.test_metrics            # no classification metrics for regression


def test_pipeline_contains_preprocessing(clf):
    _, _, res = clf
    assert list(res.pipeline.named_steps) == ["preprocess", "model"]


def test_model_ignores_unexpected_extra_columns(clf):
    spec, _, res = clf
    X = res.splits.test[spec.features]
    X_extra = X.assign(unexpected_column=999)
    assert np.array_equal(res.pipeline.predict(X), res.pipeline.predict(X_extra))


def test_unseen_category_does_not_crash(clf):
    spec, _, res = clf
    X = res.splits.test[spec.features].head(5).copy()
    X["region"] = "antarctica"
    assert len(res.pipeline.predict(X)) == 5


def test_training_is_reproducible():
    _, _, a = _train("classification", n=600, seed=5)
    _, _, b = _train("classification", n=600, seed=5)
    assert a.selected_algorithm == b.selected_algorithm
    assert a.test_metrics == b.test_metrics


@pytest.mark.parametrize("fixture_name", ["clf", "reg"])
def test_save_and_reload_round_trip(fixture_name, request, tmp_path):
    spec, _, res = request.getfixturevalue(fixture_name)
    meta = build_metadata(res, task_name=spec.name, task_type=spec.task_type, target=spec.target,
                          numeric=spec.numeric_features, categorical=spec.categorical_features,
                          seed=0, data_source="test")
    path = tmp_path / "model.joblib"
    meta_path = save_model(res.pipeline, meta, path)

    loaded = joblib.load(path)
    X = res.splits.test[spec.features]
    assert np.allclose(loaded.predict(X), res.pipeline.predict(X))

    saved = json.loads(meta_path.read_text())
    assert saved["feature_order"] == spec.features
    assert saved["task_type"] == spec.task_type
    assert saved["rows"]["test_reference"] == len(res.splits.test)
    assert saved["environment"]["scikit_learn"]


def test_classification_metrics_known_values():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], y_score=[0.1, 0.6, 0.7, 0.9])
    assert m["accuracy"] == 0.75
    assert m["roc_auc"] == 1.0


def test_roc_auc_is_none_when_only_one_class_present():
    m = classification_metrics([1, 1, 1], [1, 0, 1], y_score=[0.9, 0.2, 0.8])
    assert m["roc_auc"] is None


def test_multiclass_metrics():
    y = [0, 1, 2, 2, 1, 0]
    proba = np.eye(3)[y] * 0.8 + 0.2 / 3
    m = classification_metrics(y, y, y_score=proba, classes=[0, 1, 2])
    assert m["f1"] == 1.0 and m["roc_auc"] == 1.0


def test_regression_metrics_known_values():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(4 / 3))
