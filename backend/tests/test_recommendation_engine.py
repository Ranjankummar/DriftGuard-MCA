"""Phase 6: the recommendation policy — every path, plus invariants checked over all combinations."""
import itertools
import json

import pytest

from app.ml.data_validation import InputValidationResult
from app.ml.drift_detection import DRIFT, INCONCLUSIVE, NO_DRIFT, DatasetDriftResult, MultivariateResult
from app.ml.performance_evaluation import (
    BASELINE_UNAVAILABLE, CONFIRMED, IMPROVED, INSUFFICIENT_LABELS, MINOR, NO_DEGRADATION, NOT_EVALUATED, POSSIBLE,
    PerformanceResult,
)
from app.ml.prediction_analysis import PredictionAnalysisResult
from app.ml.recommendation_engine import (
    INVESTIGATE, MONITOR, RECOMMENDATIONS, RETRAIN, RecommendationPolicy, recommend,
)
from app.ml.validation_report import ValidationReport


# ------------------------------------------------------------------ evidence factories
def drift(status=NO_DRIFT, drifted=(), n_features=6, auc=0.5, insufficient=0):
    from app.ml.drift_detection import FeatureDriftResult
    feats = [FeatureDriftResult(f, "numeric", "Kolmogorov-Smirnov", 500, 500, status=DRIFT) for f in drifted]
    mv = MultivariateResult(True, auc, 0.01, auc >= 0.55, [], "mv")
    return DatasetDriftResult(status, feats, n_features, n_features - insufficient, len(drifted),
                              0, insufficient, len(drifted) / n_features, mv, "", {})


def preds(status=NO_DRIFT, anomalies=()):
    return PredictionAnalysisResult("classification", 500, 500, status, "pred explanation",
                                    anomalies=[{"code": a, "message": a} for a in anomalies])


def perf(status=NOT_EVALUATED, n_new=2000):
    labels = status != NOT_EVALUATED
    return PerformanceResult("classification", status, labels, f"perf {status}", "f1" if labels else None,
                             new={"n": n_new} if labels else None,
                             degradation_test={"relative_worsening": 0.1, "ci_low": -0.08, "ci_high": -0.02}
                             if labels and status not in (INSUFFICIENT_LABELS, BASELINE_UNAVAILABLE) else None)


def rec(d=None, p=None, f=None, ref_rows=1200, **kw):
    return recommend(d or drift(), p or preds(), f or perf(), reference_labelled_rows=ref_rows, **kw)


def rule(r, rid):
    return next(x for x in r.rules if x["id"] == rid)


# ------------------------------------------------------------------ the three outcomes
def test_monitor_when_nothing_changed():
    r = rec(f=perf(NO_DEGRADATION))
    assert r.status == MONITOR and r.priority == "low"
    assert not any(x["result"] for x in r.rules if x["id"].startswith("I"))


def test_monitor_without_labels_states_concept_drift_risk():
    r = rec()
    assert r.status == MONITOR
    assert any("concept drift" in s for s in r.risks)
    assert any("collect labels" in s.lower() for s in r.next_actions)


def test_policy_can_require_investigation_without_labels():
    r = rec(policy=RecommendationPolicy(investigate_when_unlabelled=True))
    assert r.status == INVESTIGATE and rule(r, "I8")["result"]


def test_retraining_when_degradation_confirmed_and_enough_data():
    r = rec(f=perf(CONFIRMED))
    assert r.status == RETRAIN and r.priority == "high"
    assert r.retraining["eligible"] and all(rule(r, i)["result"] for i in ("R1", "R2", "R3"))
    assert any("concept drift" in s for s in r.reasons)          # degradation with no input drift
    assert r.automatic_replacement is False
    assert any("approv" in s for s in r.next_actions)


def test_retraining_reason_mentions_input_drift_when_present():
    r = rec(d=drift("Partial Drift", ["income"]), f=perf(CONFIRMED))
    assert r.status == RETRAIN and any("income" in s for s in r.reasons)


def test_confirmed_degradation_but_too_little_data_means_investigate():
    r = rec(f=perf(CONFIRMED, n_new=100), ref_rows=1000)
    assert r.status == INVESTIGATE and r.priority == "high"
    assert rule(r, "I6")["result"] and not rule(r, "R3")["result"]
    assert any("Collect more labelled data" in s for s in r.next_actions)


def test_total_labelled_rows_requirement():
    r = rec(f=perf(CONFIRMED, n_new=300), ref_rows=100)          # 400 < 500
    assert r.status == INVESTIGATE


# ------------------------------------------------------------------ drift alone never retrains
@pytest.mark.parametrize("status", ["Partial Drift", "Dataset Drift"])
def test_drift_without_labels_is_investigate(status):
    r = rec(d=drift(status, ["a", "b", "c", "d", "e", "f"]), p=preds(DRIFT))
    assert r.status == INVESTIGATE
    assert any("Collect actual labels" in s for s in r.next_actions)


def test_single_feature_drift_does_not_retrain():
    r = rec(d=drift("Partial Drift", ["age"]), f=perf(NO_DEGRADATION))
    assert r.status == INVESTIGATE and r.priority == "low"
    assert any("retraining is not needed now" in s for s in r.reasons)


def test_dataset_drift_unlabelled_is_high_priority():
    assert rec(d=drift("Dataset Drift", ["a", "b"])).priority == "high"


# ------------------------------------------------------------------ other investigate signals
@pytest.mark.parametrize("status,priority", [(POSSIBLE, "high"), (MINOR, "medium"),
                                             (INSUFFICIENT_LABELS, "low"), (BASELINE_UNAVAILABLE, "low")])
def test_uncertain_performance_is_investigate(status, priority):
    r = rec(f=perf(status))
    assert r.status == INVESTIGATE and r.priority == priority and rule(r, "I5")["result"]


def test_prediction_shift_alone():
    r = rec(p=preds(DRIFT))
    assert r.status == INVESTIGATE and r.priority == "medium" and rule(r, "I3")["result"]


def test_anomaly_alone_and_extrapolation_risk():
    r = rec(p=preds(NO_DRIFT, ["extreme_predictions"]))
    assert r.status == INVESTIGATE and rule(r, "I4")["result"]
    assert any("extrapolating" in s for s in r.risks)


def test_inconclusive_drift_is_low_priority_investigate():
    r = rec(d=drift(INCONCLUSIVE))
    assert r.status == INVESTIGATE and r.priority == "low"


def test_multivariate_only_signal():
    r = rec(d=drift(NO_DRIFT, auc=0.7))
    assert r.status == INVESTIGATE and rule(r, "I2")["result"]


def test_data_quality_warning_triggers_investigation():
    v = InputValidationResult()
    rep = ValidationReport("new dataset")
    rep.add("unseen_categories", "warning", "region has 'central'", column="region")
    rep.add("constant_column", "info", "x constant")
    v.reports["compatibility"] = rep
    r = recommend(drift(), preds(), perf(NO_DEGRADATION), v, 1200)
    assert r.status == INVESTIGATE and rule(r, "I7")["result"]
    assert any(e["signal"] == "unseen_categories" for e in r.evidence)


def test_info_level_validation_issues_are_ignored():
    v = InputValidationResult()
    rep = ValidationReport("new dataset")
    rep.add("duplicate_rows", "info", "dupes")
    v.reports["new"] = rep
    assert recommend(drift(), preds(), perf(NO_DEGRADATION), v, 1200).status == MONITOR


def test_improved_performance_with_drift():
    r = rec(d=drift("Partial Drift", ["x"]), f=perf(IMPROVED))
    assert r.status == INVESTIGATE and r.priority == "low"


# ------------------------------------------------------------------ persistence
def test_persistent_drift_raises_priority():
    d = drift("Partial Drift", ["x"])
    short = rec(d=d, drift_history=[False, True])                 # 2 in a row
    lasting = rec(d=d, drift_history=[True, True])                # 3 in a row
    assert short.priority == "medium" and not short.retraining["drift_persistent"]
    assert lasting.priority == "high" and lasting.retraining["drift_persistent"]
    assert lasting.status == INVESTIGATE                          # persistence alone never retrains


def test_persistence_threshold_is_configurable():
    r = rec(d=drift("Partial Drift", ["x"]), drift_history=[True], policy=RecommendationPolicy(persistence_windows=2))
    assert r.retraining["drift_persistent"]


def test_non_persistent_drift_retraining_carries_risk():
    r = rec(d=drift("Partial Drift", ["x"]), f=perf(CONFIRMED), drift_history=[False, False])
    assert r.status == RETRAIN and any("not yet persistent" in s for s in r.risks)


# ------------------------------------------------------------------ invariants over every combination
DRIFTS = [NO_DRIFT, INCONCLUSIVE, "Partial Drift", "Dataset Drift"]
PREDS = [NO_DRIFT, INCONCLUSIVE, DRIFT]
PERFS = [NOT_EVALUATED, INSUFFICIENT_LABELS, BASELINE_UNAVAILABLE, NO_DEGRADATION, IMPROVED, MINOR, POSSIBLE, CONFIRMED]
ROWS = [50, 2000]
ANOM = [(), ("extreme_predictions",)]


def test_invariants_hold_for_all_combinations():
    count = 0
    for ds, ps, fs, rows, an in itertools.product(DRIFTS, PREDS, PERFS, ROWS, ANOM):
        d = drift(ds, ["a"] if ds in ("Partial Drift", "Dataset Drift") else [])
        r = recommend(d, preds(ps, an), perf(fs, rows), reference_labelled_rows=rows)
        count += 1
        assert r.status in RECOMMENDATIONS                                     # exactly one of three
        assert r.automatic_replacement is False                                # never auto-replace
        if r.status == RETRAIN:                                                # retrain only on confirmed loss
            assert fs == CONFIRMED and rows >= 200
        if fs == NOT_EVALUATED:                                                # no labels -> never retrain
            assert r.status != RETRAIN
        if fs == CONFIRMED and rows >= 200:                                    # confirmed + data -> retrain
            assert r.status == RETRAIN
        if r.status == MONITOR:                                                # monitor only when quiet
            assert ds == NO_DRIFT and ps == NO_DRIFT and not an
        assert r.reasons and r.next_actions and r.risks and len(r.rules) == 11
    assert count == 4 * 3 * 8 * 2 * 2


def test_json_serialisable():
    r = rec(d=drift("Partial Drift", ["x"]), f=perf(CONFIRMED), drift_history=[True])
    d = json.loads(json.dumps(r.to_dict()))
    assert d["status"] == RETRAIN and d["policy"]["min_labelled_rows_for_retraining"] == 500


@pytest.mark.parametrize("bad", [{"min_labelled_rows_for_retraining": 5}, {"min_new_labelled_rows_for_retraining": 0},
                                 {"persistence_windows": 0}])
def test_invalid_policy(bad):
    with pytest.raises(ValueError):
        RecommendationPolicy(**bad)
