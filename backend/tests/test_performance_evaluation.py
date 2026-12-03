"""Phase 5: performance metrics, degradation decisions and the no-label rule."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, mean_squared_error

from app.ml.performance_evaluation import (
    BASELINE_UNAVAILABLE, CONFIRMED, IMPROVED, INSUFFICIENT_LABELS, MINOR, NO_DEGRADATION, NOT_EVALUATED,
    POSSIBLE, PerformanceConfig, _macro_f1_codes, _rmse, align_labels, bootstrap_change,
    classification_report_full, evaluate_performance, regression_report_full,
)
from app.ml.prediction_analysis import PRED_COL

RNG = np.random.default_rng(0)


def clf_frames(n_ref, n_new, acc_ref, acc_new, seed=0):
    """Binary labels with predictions correct at a chosen rate."""
    r = np.random.default_rng(seed)
    def make(n, acc):
        y = r.integers(0, 2, n)
        pred = np.where(r.random(n) < acc, y, 1 - y)
        p1 = np.clip(np.where(pred == 1, 0.8, 0.2) + r.normal(0, 0.05, n), 0, 1)
        return pd.DataFrame({"y": y}), pd.DataFrame({PRED_COL: pred, "probability_0": 1 - p1, "probability_1": p1})
    (rd, rp), (nd, np_) = make(n_ref, acc_ref), make(n_new, acc_new)
    return rd, nd, rp, np_


def reg_frames(n, noise_ref, noise_new, bias_new=0.0, seed=0):
    r = np.random.default_rng(seed)
    def make(noise, bias):
        y = r.normal(100, 20, n)
        return pd.DataFrame({"y": y}), pd.DataFrame({PRED_COL: y + bias + r.normal(0, noise, n)})
    (rd, rp), (nd, np_) = make(noise_ref, 0), make(noise_new, bias_new)
    return rd, nd, rp, np_


def run_clf(*args, **kw):
    rd, nd, rp, np_ = clf_frames(*args, **kw)
    return evaluate_performance("classification", [0, 1], rd, nd, "y", rp, np_)


# ------------------------------------------------------------------ metrics
def test_full_classification_report():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    rep = classification_report_full(y, p, classes=[0, 1, 2])
    assert rep["metrics"]["accuracy"] == pytest.approx(4 / 6)
    assert rep["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert rep["confusion_matrix"]["labels"] == ["0", "1", "2"]
    assert [c["support"] for c in rep["per_class"]] == [2, 2, 2]
    assert rep["metrics"]["roc_auc"] is None                     # no probabilities given


def test_confusion_matrix_includes_unknown_labels():
    rep = classification_report_full(np.array([0, 1, 5]), np.array([0, 1, 1]), classes=[0, 1])
    assert rep["confusion_matrix"]["labels"] == ["0", "1", "5"]


def test_regression_report_has_no_classification_metrics():
    rep = regression_report_full([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert set(rep["metrics"]) == {"mae", "rmse", "r2", "mean_error"}
    assert rep["metrics"]["mean_error"] == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_fast_macro_f1_matches_sklearn(seed):
    r = np.random.default_rng(seed)
    t, p = r.integers(0, 4, 300), r.integers(0, 4, 300)
    p[p == 3] = 2                                                 # class 3 never predicted
    assert _macro_f1_codes(t, p, 4) == pytest.approx(f1_score(t, p, average="macro", zero_division=0))


def test_fast_rmse_matches_sklearn():
    t, p = RNG.normal(size=100), RNG.normal(size=100)
    assert _rmse(t, p) == pytest.approx(np.sqrt(mean_squared_error(t, p)))


def test_align_labels():
    assert align_labels(pd.Series([1.0, 0.0]), [0, 1]).tolist() == [1, 0]
    assert align_labels(pd.Series([1.5, 0.0]), [0, 1]).tolist() == [1.5, 0.0]     # not whole numbers: untouched
    assert align_labels(pd.Series(["a", "b"]), ["a", "b"]).tolist() == ["a", "b"]


def test_bootstrap_is_reproducible_and_brackets_observed():
    rd, nd, rp, np_ = clf_frames(500, 500, 0.85, 0.75)
    a = bootstrap_change("classification", rd.y, rp[PRED_COL], nd.y, np_[PRED_COL], 500, seed=3)
    b = bootstrap_change("classification", rd.y, rp[PRED_COL], nd.y, np_[PRED_COL], 500, seed=3)
    assert a == b and a["ci_low"] <= a["observed_change"] <= a["ci_high"]


# ------------------------------------------------------------------ statuses
def test_no_labels_means_not_evaluated():
    rd, nd, rp, np_ = clf_frames(300, 300, 0.8, 0.8)
    res = evaluate_performance("classification", [0, 1], rd, nd.drop(columns="y"), "y", rp, np_)
    assert res.status == NOT_EVALUATED and not res.labels_available
    assert res.new is None and res.reference is None and res.comparison == []
    assert "cannot be confirmed" in res.explanation
    res2 = evaluate_performance("classification", [0, 1], rd, nd, None, rp, np_)
    assert res2.status == NOT_EVALUATED


def test_all_labels_missing_means_not_evaluated():
    rd, nd, rp, np_ = clf_frames(300, 300, 0.8, 0.8)
    res = evaluate_performance("classification", [0, 1], rd, nd.assign(y=np.nan), "y", rp, np_)
    assert res.status == NOT_EVALUATED


def test_insufficient_labels():
    rd, nd, rp, np_ = clf_frames(300, 20, 0.8, 0.8)
    res = evaluate_performance("classification", [0, 1], rd, nd, "y", rp, np_)
    assert res.status == INSUFFICIENT_LABELS and res.new is not None and res.degradation_test is None


def test_baseline_unavailable():
    rd, nd, rp, np_ = clf_frames(300, 300, 0.8, 0.8)
    res = evaluate_performance("classification", [0, 1], rd.drop(columns="y"), nd, "y", rp, np_)
    assert res.status == BASELINE_UNAVAILABLE and res.new["metrics"]["accuracy"] > 0.7


def test_degradation_confirmed():
    res = run_clf(2000, 2000, 0.85, 0.70)
    assert res.status == CONFIRMED and res.degradation_confirmed
    assert res.degradation_test["ci_high"] < 0
    assert any(c["primary"] and c["direction"] == "worse" for c in res.comparison)


def test_no_degradation():
    res = run_clf(2000, 2000, 0.80, 0.80, seed=2)
    assert res.status == NO_DEGRADATION and not res.degradation_confirmed


def test_minor_degradation_large_sample_small_drop():
    res = run_clf(30000, 30000, 0.80, 0.785, seed=3)            # ~2 % drop, very precise
    assert res.status == MINOR


def test_possible_degradation_few_labels():
    res = run_clf(40, 40, 0.80, 0.68, seed=4)                   # big drop, wide uncertainty
    assert res.status in {POSSIBLE, CONFIRMED}
    assert res.degradation_test["relative_worsening"] >= 0.05


def test_improved():
    res = run_clf(2000, 2000, 0.70, 0.85, seed=5)
    assert res.status == IMPROVED


def test_regression_degradation_and_bias():
    rd, nd, rp, np_ = reg_frames(2000, 5, 10, bias_new=-6)
    res = evaluate_performance("regression", None, rd, nd, "y", rp, np_)
    assert res.status == CONFIRMED and res.primary_metric == "rmse"
    assert any("under-predicts" in s for s in res.indicators)
    names = {c["metric"] for c in res.comparison}
    assert "accuracy" not in names and "f1" not in names
    assert "predicted_vs_actual" in res.charts and len(res.charts["predicted_vs_actual"]["new"]) == 400


def test_regression_stable():
    rd, nd, rp, np_ = reg_frames(2000, 5, 5, seed=7)
    res = evaluate_performance("regression", None, rd, nd, "y", rp, np_)
    assert res.status == NO_DEGRADATION


def test_partial_labels_excluded_and_reported():
    rd, nd, rp, np_ = clf_frames(500, 500, 0.8, 0.8, seed=8)
    nd = nd.astype({"y": float})
    nd.loc[:99, "y"] = np.nan
    res = evaluate_performance("classification", [0, 1], rd, nd, "y", rp, np_)
    assert res.new["n"] == 400
    assert any("100 new rows had no label" in s for s in res.limitations)


def test_class_balance_change_note():
    r = np.random.default_rng(9)
    y_ref, y_new = r.choice([0, 1], 2000, p=[0.7, 0.3]), r.choice([0, 1], 2000, p=[0.4, 0.6])
    mk = lambda y: (pd.DataFrame({"y": y}), pd.DataFrame({PRED_COL: np.where(r.random(len(y)) < 0.8, y, 1 - y)}))  # noqa: E731
    (rd, rp), (nd, np_) = mk(y_ref), mk(y_new)
    res = evaluate_performance("classification", [0, 1], rd, nd, "y", rp, np_)
    assert any("class balance" in s for s in res.limitations)


def test_result_json_serialisable():
    res = run_clf(500, 500, 0.8, 0.7)
    d = json.loads(json.dumps(res.to_dict()))
    assert d["charts"]["confusion_new"]["labels"] == ["0", "1"]


def test_config_validation():
    with pytest.raises(ValueError):
        PerformanceConfig(bootstrap_iterations=10)
    with pytest.raises(ValueError):
        PerformanceConfig(confidence_level=1.2)
