"""Phase 5 integration: the full pipeline on the four controlled scenarios."""
import json

import pytest

from app.ml.drift_detection import DriftConfig
from app.ml.model_loader import inspect_model
from app.ml.performance_evaluation import CONFIRMED, NO_DEGRADATION, NOT_EVALUATED
from app.ml.synthetic_data import generate_dataset
from app.services.analysis_service import AnalysisConfig, run_analysis

FAST = AnalysisConfig(drift=DriftConfig(multivariate_check=False))


@pytest.fixture(scope="module")
def setup(clf_pipeline):
    info, _ = inspect_model(clf_pipeline)
    return clf_pipeline, info, generate_dataset("classification", 2000, 300)


def test_concept_drift_only_visible_with_labels(setup):
    model, info, ref = setup
    new = generate_dataset("classification", 2000, 301, "concept_drift")
    out = run_analysis(model, info, ref, new, "default", FAST)
    assert out.completed
    assert out.drift.n_drifted == 0                         # inputs unchanged
    assert out.performance.status == CONFIRMED              # only labels reveal it


def test_covariate_drift_without_degradation(setup):
    model, info, ref = setup
    new = generate_dataset("classification", 2000, 302, "covariate_drift")
    out = run_analysis(model, info, ref, new, "default", FAST)
    assert out.drift.n_drifted >= 2
    assert out.performance.status == NO_DEGRADATION         # drift is not degradation


def test_without_labels(setup):
    model, info, ref = setup
    new = generate_dataset("classification", 500, 303, "covariate_drift").drop(columns="default")
    out = run_analysis(model, info, ref, new, None, FAST)
    assert out.performance.status == NOT_EVALUATED
    assert "correct" not in out.prediction_table
    json.dumps(out.to_dict(), default=str)


def test_invalid_inputs_stop_pipeline(setup):
    model, info, ref = setup
    out = run_analysis(model, info, ref, ref.drop(columns=["age"]), "default", FAST)
    assert not out.completed and out.drift is None and out.performance is None


def test_prediction_table_matches_rows(setup):
    model, info, ref = setup
    new = generate_dataset("classification", 400, 304)
    out = run_analysis(model, info, ref, new, "default", FAST)
    t = out.prediction_table
    assert len(t) == 400 and {"prediction", "confidence", "correct"} <= set(t.columns)
    assert t["correct"].mean() == pytest.approx(out.performance.new["metrics"]["accuracy"])


# ------------------------------------------------------------------ Phase 6: recommendation in the pipeline
def test_pipeline_recommendations(setup):
    from app.ml.recommendation_engine import INVESTIGATE, MONITOR, RETRAIN
    model, info, ref = setup
    cases = {"stable": MONITOR, "covariate_drift": INVESTIGATE, "concept_drift": RETRAIN}
    for i, (scenario, expected) in enumerate(cases.items()):
        new = generate_dataset("classification", 2000, 310 + i, scenario)
        out = run_analysis(model, info, ref, new, "default", FAST)
        assert out.recommendation.status == expected, scenario
    unlabelled = generate_dataset("classification", 2000, 320, "concept_drift").drop(columns="default")
    out = run_analysis(model, info, ref, unlabelled, None, FAST)
    assert out.recommendation.status == MONITOR                 # undetectable without labels...
    assert any("concept drift" in s for s in out.recommendation.risks)   # ...and the report says so
