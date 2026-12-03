"""Phase 10: experiment framework — no look-ahead, strategy behaviour, metrics, aggregation, real-data checks."""
import numpy as np
import pandas as pd
import pytest

import app.ml.experiments as ex
from app.ml.experiments import (
    SimulationConfig, Stream, StrategySpec, _mean_ci, aggregate, default_strategies, paired_comparisons,
    run_suite, simulate, synthetic_stream, windows_from_frame,
)
from app.ml.real_data import (
    EXPECTED_COLUMNS, DatasetUnavailable, electricity_windows, load_electricity, verify_electricity,
)

CFG = SimulationConfig()
STATIC, PERIODIC = StrategySpec("A", "static", "static"), StrategySpec("B", "periodic", "periodic", period=5)
PERSIST = StrategySpec("C", "persistence", "persistence", persistence=3)


@pytest.fixture(scope="module")
def heat():
    return synthetic_stream("regression", "sudden", "covariate", seed=5)


def test_synthetic_stream_structure():
    s = synthetic_stream("classification", "sudden", "concept", seed=1)
    assert len(s.windows) == 30 and all(len(w) == 300 for w in s.windows)
    assert s.drift_start == 10 and s.drift_weights[9] == 0 and s.drift_weights[10] == 1
    assert "window" not in s.windows[0].columns
    assert synthetic_stream("classification", "stable", "covariate", 1).drift_start is None


def test_windows_from_frame():
    w = windows_from_frame(pd.DataFrame({"x": range(1000)}), 336)
    assert len(w) == 2 and w[1]["x"].iloc[0] == 336


def test_static_never_retrains(heat):
    r = simulate(heat, STATIC, CFG, 1)
    assert r["retraining_events"] == 0 and r["evaluated_windows"] == 27 and len(r["per_window"]) == 27
    assert r["primary_metric"] == "rmse" and not r["higher_is_better"]


def test_periodic_retrains_on_schedule(heat):
    r = simulate(heat, PERIODIC, CFG, 1)
    assert r["retraining_events"] == 27 // 5
    assert [w["window"] for w in r["per_window"] if w["retrained"]] == [7, 12, 17, 22, 27]
    assert r["unnecessary_updates"] == 1                         # window 7 is before drift onset (10)


def test_persistence_detects_with_delay_at_least_k_minus_1(heat):
    r = simulate(heat, PERSIST, CFG, 1)
    assert r["drift_detected"] and r["detection_delay_windows"] >= 2
    assert r["retraining_events"] >= 1 and r["unnecessary_updates"] == 0
    first_retrain = next(w["window"] for w in r["per_window"] if w["retrained"])
    assert first_retrain >= heat.drift_start + 2


def test_persistence_ablation_detects_sooner(heat):
    k3 = simulate(heat, PERSIST, CFG, 1)
    k1 = simulate(heat, StrategySpec("C1", "k1", "persistence", persistence=1), CFG, 1)
    assert k1["detection_delay_windows"] <= k3["detection_delay_windows"]


def test_retraining_beats_static_after_heat_wave(heat):
    a, c = simulate(heat, STATIC, CFG, 1), simulate(heat, PERSIST, CFG, 1)
    assert c["primary_post_drift"] < a["primary_post_drift"]            # lower RMSE


def test_no_retraining_without_performance_evidence():
    """Covariate drift that does not hurt the credit model: alarm yes, retraining no."""
    s = synthetic_stream("classification", "sudden", "covariate", seed=3)
    r = simulate(s, PERSIST, CFG, 3)
    assert r["drift_detected"] is True and r["retraining_events"] == 0


def test_acceptance_gate_blocks_candidates(heat):
    strict = SimulationConfig(min_relative_improvement=10.0)            # impossible to pass
    r = simulate(heat, PERSIST, strict, 1)
    assert r["retraining_attempts"] >= 1 and r["retraining_events"] == 0


def test_stable_stream_has_few_false_alarms():
    s = synthetic_stream("classification", "stable", "covariate", seed=4)
    r = simulate(s, PERSIST, CFG, 4)
    assert r["false_alarm_rate"] <= 0.1 and r["detection_delay_windows"] is None


def test_no_look_ahead(monkeypatch):
    """Every row a model is trained on comes from a window that was already predicted."""
    rng = np.random.default_rng(0)
    windows = []
    for i in range(12):
        x = i + rng.random(200) * 0.5                                      # integer part = window index
        windows.append(pd.DataFrame({"x": x, "z": rng.normal(size=200), "y": (x + rng.normal(size=200)) * (1 if i < 6 else -1)}))
    stream = Stream("tt", "regression", windows, ["x", "z"], [], "y", 6)
    seen = {"max_predicted": -1}
    real_pred, real_fit = ex._pred_frame, ex._fit

    def spy_pred(model, X, task):
        seen["max_predicted"] = max(seen["max_predicted"], int(np.floor(X["x"].max())))
        return real_pred(model, X, task)

    def spy_fit(pipe, df, feats, target):
        assert int(np.floor(df["x"].max())) <= max(seen["max_predicted"], 2), "trained on a future window"
        return real_fit(pipe, df, feats, target)

    monkeypatch.setattr(ex, "_pred_frame", spy_pred)
    monkeypatch.setattr(ex, "_fit", spy_fit)
    for s in (PERIODIC, PERSIST, StrategySpec("C1", "k1", "persistence", persistence=1)):
        seen["max_predicted"] = -1
        simulate(stream, s, SimulationConfig(), 0)


def test_label_delay_changes_training_data(heat):
    delayed = simulate(heat, PERIODIC, SimulationConfig(label_delay=2), 1)
    assert delayed["retraining_events"] == 5                             # still retrains, but on older windows


def test_reproducible(heat):
    a, b = simulate(heat, PERSIST, CFG, 7), simulate(heat, PERSIST, CFG, 7)
    assert a["primary_overall"] == b["primary_overall"] and a["per_window"] == b["per_window"]


def test_mean_ci():
    r = _mean_ci([1.0, 2.0, 3.0])
    assert r["mean"] == 2 and r["std"] == 1 and r["ci_low"] < 2 < r["ci_high"] and r["n"] == 3
    assert _mean_ci([None, None])["mean"] is None
    assert _mean_ci([5.0])["ci_low"] is None  # one seed: no interval


def test_suite_aggregation_and_comparisons():
    factory = lambda seed: [synthetic_stream("classification", "sudden", "covariate", seed, n_windows=8, start=5)]  # noqa: E731
    strategies = [s for s in default_strategies() if s.key in ("A", "B", "C")]
    res = run_suite(factory, [1, 2], strategies, SimulationConfig(), None)
    assert len(res["runs"]) == 6
    summ = {r["strategy"]: r for r in res["summary"]}
    assert set(summ) == {"A", "B", "C"} and summ["A"]["seeds"] == 2
    assert summ["A"]["retraining_events"]["mean"] == 0
    assert len(summ["C"]["mean_curve"]) == 5
    comps = {c["baseline"]: c for c in res["comparisons"]}
    assert set(comps) == {"A", "B"} and comps["A"]["update_difference"]["n"] == 2


def test_strategy_spec_validation():
    with pytest.raises(ValueError):
        StrategySpec("X", "x", "magic")
    with pytest.raises(ValueError):
        StrategySpec("X", "x", "periodic", period=0)
    with pytest.raises(ValueError):
        SimulationConfig(initial_windows=0)


# ------------------------------------------------------------------ real data (offline: fixtures only)
def fake_electricity(n=45312, shuffle=False):
    rng = np.random.default_rng(0)
    day_idx = np.arange(n) // 48
    df = pd.DataFrame({
        "date": day_idx / day_idx.max(), "day": (day_idx % 7 + 1).astype(str), "period": (np.arange(n) % 48) / 47,
        "nswprice": rng.random(n), "nswdemand": rng.random(n), "vicprice": rng.random(n), "vicdemand": rng.random(n),
        "transfer": rng.random(n), "class": np.where(rng.random(n) < 0.42, "UP", "DOWN"),
    })[EXPECTED_COLUMNS]
    return df.sample(frac=1, random_state=0).reset_index(drop=True) if shuffle else df


def test_verify_electricity_accepts_valid_schema():
    rep = verify_electricity(fake_electricity())
    assert rep["ok"], [c for c in rep["checks"] if not c["passed"]]
    assert 0.4 < rep["naive_previous_label_accuracy"] < 0.6        # random labels -> no autocorrelation


def test_verify_electricity_rejects_problems():
    assert not verify_electricity(fake_electricity(shuffle=True))["ok"]               # not chronological
    assert not verify_electricity(fake_electricity().drop(columns=["transfer"]))["ok"]
    bad = fake_electricity()
    bad.loc[0, "class"] = "SIDEWAYS"
    assert not verify_electricity(bad)["ok"]
    assert not verify_electricity(fake_electricity(1000))["ok"]                          # wrong row count


def test_electricity_windows_drop_date():
    w = electricity_windows(fake_electricity())
    assert len(w) == 45312 // 336 and len(w[0]) == 336
    assert "date" not in w[0].columns
    assert not pd.api.types.is_numeric_dtype(w[0]["class"]) and not pd.api.types.is_numeric_dtype(w[0]["day"])


def test_load_electricity_offline(tmp_path):
    with pytest.raises(DatasetUnavailable):
        load_electricity(tmp_path / "missing.csv", allow_download=False)
    fake_electricity(500).to_csv(tmp_path / "e.csv", index=False)
    assert len(load_electricity(tmp_path / "e.csv", allow_download=False)) == 500


def test_single_seed_gives_no_confidence_interval():
    from app.ml.experiments import _mean_ci
    one = _mean_ci([0.5])
    assert one["mean"] == 0.5 and one["ci_low"] is None and one["ci_high"] is None and one["std"] is None
    two = _mean_ci([0.4, 0.6])
    assert two["ci_low"] < 0.5 < two["ci_high"]


def test_interrupted_runs_are_marked_failed(tmp_path, monkeypatch):
    from app.core.config import Settings
    from app.database.database import _session_factory, init_db
    from app.database.models import ExperimentRun
    from app.services import experiment_service
    settings = Settings(storage_dir=tmp_path)
    settings.ensure_directories()
    init_db(settings)
    db = _session_factory(settings.db_url)()
    db.add(ExperimentRun(name="cut off", status="running", config={}))
    db.commit()
    assert experiment_service.mark_interrupted_runs(settings) == 1
    db.expire_all()
    run = db.query(ExperimentRun).one()
    assert run.status == "failed" and "Interrupted" in run.error_message
    experiment_service.create_run(db, "next", {})  # no longer blocked by a 409
    db.close()


def test_second_concurrent_run_is_rejected(tmp_path):
    import pytest
    from app.core.config import Settings
    from app.core.errors import ConflictError
    from app.database.database import _session_factory, init_db
    from app.services import experiment_service
    settings = Settings(storage_dir=tmp_path)
    settings.ensure_directories()
    init_db(settings)
    db = _session_factory(settings.db_url)()
    experiment_service.create_run(db, "first", {})
    with pytest.raises(ConflictError):
        experiment_service.create_run(db, "second", {})
    db.close()
