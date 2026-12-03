"""Phase 5: prediction generation and prediction-distribution analysis."""
import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVC

from app.ml.drift_detection import DRIFT, NO_DRIFT
from app.ml.model_loader import inspect_model
from app.ml.prediction_analysis import (
    CONF_COL, PRED_COL, PredictionConfig, PredictionError, analyze_predictions, build_prediction_table,
    generate_predictions,
)
from app.ml.synthetic_data import TASKS, generate_dataset

CLF, REG = TASKS["classification"], TASKS["regression"]


@pytest.fixture(scope="module")
def clf(clf_pipeline):
    return clf_pipeline, inspect_model(clf_pipeline)[0]


@pytest.fixture(scope="module")
def reg(reg_pipeline):
    return reg_pipeline, inspect_model(reg_pipeline)[0]


def test_classification_predictions_have_probabilities(clf):
    model, info = clf
    df = generate_dataset("classification", 200, 9)
    p = generate_predictions(model, info, df, CLF.features)
    assert list(p.columns) == [PRED_COL, "probability_0", "probability_1", CONF_COL]
    assert np.allclose(p[["probability_0", "probability_1"]].sum(axis=1), 1)
    assert (p[CONF_COL] >= 0.5).all() and p.index.equals(df.index)


def test_labels_are_never_used_for_predictions(clf):
    """Shuffling or deleting the target must not change any prediction."""
    model, info = clf
    df = generate_dataset("classification", 300, 10)
    base = generate_predictions(model, info, df, CLF.features)
    shuffled = df.assign(default=np.random.default_rng(0).permutation(df["default"].to_numpy()))
    pd.testing.assert_frame_equal(base, generate_predictions(model, info, shuffled, CLF.features))
    pd.testing.assert_frame_equal(base, generate_predictions(model, info, df.drop(columns=["default"]), CLF.features))


def test_regression_predictions_have_no_probabilities(reg):
    model, info = reg
    p = generate_predictions(model, info, generate_dataset("regression", 100, 3), REG.features)
    assert list(p.columns) == [PRED_COL]


def test_classifier_without_probabilities():
    df = generate_dataset("classification", 300, 4)
    X = df[["age", "credit_score"]]
    model = SVC().fit(X, df["default"])
    info, _ = inspect_model(model)
    p = generate_predictions(model, info, df, ["age", "credit_score"])
    assert CONF_COL not in p
    res = analyze_predictions(info, p, p)
    assert any("probabilities" in s for s in res.limitations)
    assert [t["feature"] for t in res.tests] == ["predicted_class"]


def test_prediction_failure_is_clear(clf):
    model, info = clf
    bad = generate_dataset("classification", 50, 1).astype({"age": float})
    bad.loc[0, "age"] = np.nan                           # LogisticRegression cannot take NaN
    with pytest.raises(PredictionError, match="failed while predicting"):
        generate_predictions(model, info, bad, CLF.features)


def test_stable_predictions(clf):
    model, info = clf
    r = generate_predictions(model, info, generate_dataset("classification", 2000, 11), CLF.features)
    n = generate_predictions(model, info, generate_dataset("classification", 2000, 12), CLF.features)
    res = analyze_predictions(info, r, n)
    assert res.status == NO_DRIFT and not res.anomalies
    assert "not accuracy" in res.explanation


def test_shifted_class_predictions_detected_but_not_called_degradation(clf):
    model, info = clf
    r = generate_predictions(model, info, generate_dataset("classification", 2000, 13), CLF.features)
    n = generate_predictions(model, info, generate_dataset("classification", 2000, 14, "covariate_drift"), CLF.features)
    res = analyze_predictions(info, r, n)
    assert res.status == DRIFT
    share = res.summary["class_share"]["1"]
    assert share["new"] > share["reference"] + 0.1
    assert any("does not by itself prove" in s for s in res.limitations)


def test_low_confidence_anomaly(clf):
    _, info = clf
    ref = pd.DataFrame({PRED_COL: [0, 1] * 200, CONF_COL: np.full(400, 0.9)})
    new = pd.DataFrame({PRED_COL: [0, 1] * 200, CONF_COL: np.r_[np.full(300, 0.9), np.full(100, 0.52)]})
    res = analyze_predictions(info, ref, new)
    a = next(x for x in res.anomalies if x["code"] == "more_low_confidence")
    assert a["new_share"] == pytest.approx(0.25)


def test_new_predicted_class_anomaly(clf):
    _, info = clf
    ref = pd.DataFrame({PRED_COL: [0] * 200})
    new = pd.DataFrame({PRED_COL: [0] * 150 + [1] * 50})
    res = analyze_predictions(info, ref, new)
    assert any(a["code"] == "new_predicted_class" for a in res.anomalies)


def test_regression_extreme_predictions(reg):
    model, info = reg
    r = generate_predictions(model, info, generate_dataset("regression", 2000, 15), REG.features)
    n = generate_predictions(model, info, generate_dataset("regression", 2000, 16, "covariate_drift"), REG.features)
    res = analyze_predictions(info, r, n)
    assert res.status == DRIFT
    assert any(a["code"] == "extreme_predictions" for a in res.anomalies)
    assert res.summary["predicted_value"]["new"]["mean"] > res.summary["predicted_value"]["reference"]["mean"]
    assert "class_share" not in res.summary          # no classification output for regression


def test_regression_non_finite_anomaly(reg):
    _, info = reg
    ref = pd.DataFrame({PRED_COL: np.linspace(0, 10, 100)})
    new = pd.DataFrame({PRED_COL: np.r_[np.linspace(0, 10, 98), [np.nan, np.inf]]})
    res = analyze_predictions(info, ref, new)
    assert any(a["code"] == "non_finite_predictions" and a["count"] == 2 for a in res.anomalies)


def test_prediction_table_classification():
    new = pd.DataFrame({"x": [1, 2, 3], "y": [1.0, 0.0, np.nan]})
    pred = pd.DataFrame({PRED_COL: [1, 1, 0]})
    t = build_prediction_table(new, pred, "classification", "y")
    assert list(t["correct"]) == [True, False, None]           # 1.0 == 1 handled; unlabelled -> None


def test_prediction_table_regression_and_unlabelled():
    new = pd.DataFrame({"x": [1, 2], "y": [10.0, 20.0]})
    pred = pd.DataFrame({PRED_COL: [12.0, 15.0]})
    assert list(build_prediction_table(new, pred, "regression", "y")["error"]) == [2.0, -5.0]
    t = build_prediction_table(new.drop(columns="y"), pred, "regression")
    assert "error" not in t and list(t.columns) == ["x", PRED_COL]


def test_config_validation():
    with pytest.raises(ValueError):
        PredictionConfig(low_confidence_threshold=1.5)
    with pytest.raises(ValueError):
        PredictionConfig(extreme_quantiles=(0.9, 0.1))
