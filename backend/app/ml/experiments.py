"""
Research experiment framework: comparing retraining strategies on time-ordered data.

Research question
    Can a persistence-based drift-triggered retraining strategy maintain predictive
    performance while reducing unnecessary model updates, compared with static and
    periodic retraining?

Evaluation protocol (prequential, "test-then-train", window by window):
    1. The first `initial_windows` windows train the initial model (70 %) and give its
       baseline performance (30 % held out).
    2. For each later window t, IN ORDER:
         a. the current model predicts window t  -> scored with its true labels
            (scores are always computed on data the model has never seen)
         b. labels of window t become available (after `label_delay` windows)
         c. the strategy decides whether to retrain, using only data up to window t
    Nothing from the future is ever used.

Strategies
    A  static      : never retrain
    B  periodic    : retrain every `period` windows on the most recent labelled windows,
                     and always deploy the new model (the classic schedule)
    C  persistence : each window gives a SIGNAL = input drift detected (Phase 4 tests vs the
                     model's training data) OR performance degradation (Phase 5 bootstrap
                     test vs the model's baseline, on the labelled windows since the model was
                     deployed, pooled up to `persistence` windows: evidence accumulates, which
                     gives the test enough power on small windows). A retraining attempt needs
                       - `persistence` consecutive signals, AND
                       - performance evidence (degradation) in at least one of them, AND
                       - enough labelled data.
                     The candidate is deployed only if it beats the current model on a
                     held-out slice of the most recent labelled window (acceptance gate).
    C1 (ablation)  : the same as C with persistence = 1, to isolate the effect of persistence.

Metrics (per run; aggregated over seeds)
    pooled predictive metrics (classification: accuracy, precision, recall, F1;
    regression: MAE, RMSE, R²) over all evaluated windows, and before/after the drift;
    number of retraining events (deployed models), retraining attempts, retraining
    frequency, training time, performance stability (std of the per-window primary metric),
    detection delay and false-alarm rate (when the ground truth of the drift is known),
    and unnecessary updates (retrains before any drift happened).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.ml.drift_detection import DriftConfig, detect_drift
from app.ml.performance_evaluation import (
    CONFIRMED, POSSIBLE, PRIMARY_METRIC, PerformanceConfig, _macro_f1_codes, _rmse, classification_metrics,
    evaluate_performance, regression_metrics,
)
from app.ml.retraining import _standard_pipeline
from app.ml.synthetic_data import TASKS, generate_stream

DRIFT_FLAGS = ("Dataset Drift", "Partial Drift")


# =====================================================================================
# Configuration
# =====================================================================================
@dataclass(frozen=True)
class StrategySpec:
    key: str                     # short id: "A", "B", "C", "C1" ...
    name: str
    kind: str                    # "static" | "periodic" | "persistence"
    period: int = 5              # periodic: retrain every `period` evaluated windows
    persistence: int = 3         # persistence: consecutive signals required
    require_performance: bool = True
    acceptance_gate: bool = True
    # Performance statuses that count as evidence of degradation (persistence strategies).
    # "Possible" = a large drop that small labelled windows cannot yet confirm statistically;
    # the acceptance gate still blocks candidates that are not actually better.
    evidence: tuple[str, ...] = (CONFIRMED, POSSIBLE)

    def __post_init__(self):
        if self.kind not in ("static", "periodic", "persistence"):
            raise ValueError(f"unknown strategy kind {self.kind!r}")
        if self.period < 1 or self.persistence < 1:
            raise ValueError("period and persistence must be >= 1")


def default_strategies(period: int = 5, persistence: int = 3) -> list[StrategySpec]:
    return [
        StrategySpec("A", "A: No retraining", "static"),
        StrategySpec("B", f"B: Periodic (every {period} windows)", "periodic", period=period),
        StrategySpec("C", f"C: Persistence drift-triggered (k={persistence})", "persistence", persistence=persistence),
        StrategySpec("C1", "C1: Drift-triggered, no persistence (k=1) [ablation]", "persistence", persistence=1),
        StrategySpec("Cs", f"C-strict: persistence k={persistence}, confirmed degradation only [ablation]",
                     "persistence", persistence=persistence, evidence=(CONFIRMED,)),
    ]


@dataclass(frozen=True)
class SimulationConfig:
    initial_windows: int = 3            # windows used for the initial model
    train_windows: int = 3              # most recent labelled windows used for retraining
    label_delay: int = 0                # windows until labels arrive (0 = after the window is scored)
    baseline_fraction: float = 0.3      # share of the initial data held out for baseline performance
    validation_fraction: float = 0.3    # share of the most recent labelled window used by the acceptance gate
    min_relative_improvement: float = 0.01   # acceptance gate: candidate must be >= 1 % better
    max_reference_rows: int = 2000      # rows of training data kept as the drift reference
    algorithm: str = "default"          # "default" = task default (see default_algorithm)
    drift: DriftConfig = field(default_factory=lambda: DriftConfig(multivariate_check=False))
    performance: PerformanceConfig = field(default_factory=lambda: PerformanceConfig(bootstrap_iterations=300))

    def __post_init__(self):
        if self.initial_windows < 1 or self.train_windows < 1 or self.label_delay < 0:
            raise ValueError("invalid window settings")
        if not 0 < self.baseline_fraction < 0.9 or not 0 < self.validation_fraction < 0.9:
            raise ValueError("fractions must be in (0, 0.9)")


ALGORITHMS = {
    "classification": {
        "logistic_regression": lambda s: LogisticRegression(max_iter=2000),
        "decision_tree": lambda s: DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=s),
        "random_forest": lambda s: RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=1, random_state=s),
    },
    "regression": {
        "ridge_regression": lambda s: Ridge(alpha=1.0),
        "decision_tree": lambda s: DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=s),
        "random_forest": lambda s: RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=1, random_state=s),
    },
}


def default_algorithm(task_type: str) -> str:
    # Same family as the Phase 2 baselines selected on validation data.
    return "logistic_regression" if task_type == "classification" else "random_forest"


# =====================================================================================
# Data: a time-ordered stream split into windows
# =====================================================================================
@dataclass
class Stream:
    name: str
    task_type: str
    windows: list[pd.DataFrame]                 # in time order
    numeric: list[str]
    categorical: list[str]
    target: str
    drift_start: int | None = None              # window index where drift begins (None = unknown/none)
    drift_weights: list[float] | None = None    # ground truth share of drifted rows per window
    synthetic: bool = True
    description: str = ""

    @property
    def features(self) -> list[str]:
        return self.numeric + self.categorical


def synthetic_stream(task: str, pattern: str, kind: str, seed: int, n_windows: int = 30, window_size: int = 300,
                     start: int = 10, transition: int = 8, period: int = 5) -> Stream:
    spec = TASKS[task]
    params = {"stable": {}, "sudden": {"start": start}, "gradual": {"start": start, "transition": transition},
              "repeated": {"start": start, "period": period}}[pattern]
    df, truth = generate_stream(task, n_windows, window_size, seed, pattern, kind, **params)
    windows = [g.drop(columns="window").reset_index(drop=True) for _, g in df.groupby("window", sort=True)]
    return Stream(f"{task}/{kind}_{pattern}", task, windows, spec.numeric_features, spec.categorical_features,
                  spec.target, None if pattern == "stable" else start, truth["drift_weight"].tolist(), True,
                  f"synthetic {kind} drift, {pattern} pattern, {n_windows}x{window_size} rows, seed {seed}")


def windows_from_frame(df: pd.DataFrame, window_size: int) -> list[pd.DataFrame]:
    """Split an already time-ordered frame into consecutive windows (last partial window dropped)."""
    n = len(df) // window_size
    return [df.iloc[i * window_size:(i + 1) * window_size].reset_index(drop=True) for i in range(n)]


# =====================================================================================
# Simulation
# =====================================================================================
def _fit(pipe, df: pd.DataFrame, features, target) -> tuple[Any, float]:
    t0 = time.perf_counter()
    m = clone(pipe).fit(df[features], df[target])
    return m, time.perf_counter() - t0


def _primary(task: str, y, p, classes_index: pd.Index | None = None) -> float:
    if task == "classification":
        cats = classes_index if classes_index is not None else pd.Index(pd.unique(np.concatenate([np.asarray(y, object), np.asarray(p, object)])))
        t = cats.get_indexer(np.asarray(y, dtype=object))
        q = cats.get_indexer(np.asarray(p, dtype=object))
        if (t < 0).any() or (q < 0).any():
            cats = pd.Index(pd.unique(np.concatenate([np.asarray(y, object), np.asarray(p, object)])))
            t, q = cats.get_indexer(np.asarray(y, object)), cats.get_indexer(np.asarray(p, object))
        return _macro_f1_codes(t, q, len(cats))
    return _rmse(np.asarray(y, float), np.asarray(p, float))


def _pred_frame(model, X, task):
    out = pd.DataFrame({"prediction": model.predict(X)})
    if task == "classification" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        for j, c in enumerate(model.classes_):
            out[f"probability_{c}"] = proba[:, j]
    return out


def simulate(stream: Stream, strategy: StrategySpec, cfg: SimulationConfig, seed: int) -> dict[str, Any]:
    task, feats, target = stream.task_type, stream.features, stream.target
    metric, higher = PRIMARY_METRIC[task]
    algo = default_algorithm(task) if cfg.algorithm == "default" else cfg.algorithm
    pipe = _standard_pipeline(ALGORITHMS[task][algo](seed), stream.numeric, stream.categorical)
    rng = np.random.default_rng(seed)
    if len(stream.windows) <= cfg.initial_windows:
        raise ValueError("stream has no windows left to evaluate")

    # ---- initial model: fit on 70 % of the initial windows, baseline on the other 30 %
    init = pd.concat(stream.windows[:cfg.initial_windows], ignore_index=True)
    idx = rng.permutation(len(init))
    n_base = int(len(init) * cfg.baseline_fraction)
    baseline_df, fit_df = init.iloc[idx[:n_base]].reset_index(drop=True), init.iloc[idx[n_base:]].reset_index(drop=True)
    model, train_s = _fit(pipe, fit_df, feats, target)
    classes = list(getattr(model, "classes_", [])) or None

    def set_reference(train_rows: pd.DataFrame, base_rows: pd.DataFrame, mdl):
        ref = train_rows.sample(n=min(len(train_rows), cfg.max_reference_rows), random_state=seed)
        return ref[feats].reset_index(drop=True), base_rows.reset_index(drop=True), _pred_frame(mdl, base_rows[feats], task)

    reference, baseline, baseline_pred = set_reference(fit_df, baseline_df, model)
    deployed_at = cfg.initial_windows          # first window the current model has not been trained on
    total_train = train_s
    per_window, y_all, p_all = [], [], []
    run = 0
    run_has_degradation: list[bool] = []
    events = attempts = 0
    eval_windows = list(range(cfg.initial_windows, len(stream.windows)))

    for i, t in enumerate(eval_windows):
        w = stream.windows[t]
        pred = _pred_frame(model, w[feats], task)
        score = _primary(task, w[target], pred["prediction"])
        y_all.append(w[target].to_numpy())
        p_all.append(pred["prediction"].to_numpy())
        rec = {"window": t, metric: score, "retrained": False, "attempt": False, "alarm": False,
               "input_drift": None, "degraded": None, "signal": None}

        # labels of window t - label_delay are now available
        labelled_upto = t - cfg.label_delay
        labelled = [stream.windows[j] for j in range(max(0, labelled_upto - cfg.train_windows + 1), labelled_upto + 1)
                    if j >= 0] if labelled_upto >= 0 else []
        retrain_now = False

        if strategy.kind == "periodic":
            retrain_now = (i + 1) % strategy.period == 0 and bool(labelled)
        elif strategy.kind == "persistence":
            d = detect_drift(reference, w[feats], feats, None, cfg.drift)
            input_drift = d.status in DRIFT_FLAGS
            degraded = False
            first = max(deployed_at, labelled_upto - strategy.persistence + 1)
            if labelled_upto >= first:
                lw = pd.concat(stream.windows[first:labelled_upto + 1], ignore_index=True)
                lp = _pred_frame(model, lw[feats], task)
                perf = evaluate_performance(task, classes, baseline, lw, target, baseline_pred, lp, cfg.performance)
                degraded = perf.status in strategy.evidence
            signal = input_drift or degraded
            run = run + 1 if signal else 0
            run_has_degradation = (run_has_degradation + [degraded])[-strategy.persistence:] if signal else []
            rec.update(input_drift=input_drift, degraded=degraded, signal=signal)
            if run == strategy.persistence:
                rec["alarm"] = True                                   # persistent drift confirmed (one alarm per run)
            perf_ok = (not strategy.require_performance) or any(run_has_degradation)
            if run >= strategy.persistence and perf_ok and labelled:
                retrain_now = True

        if retrain_now:
            data = pd.concat(labelled, ignore_index=True)
            if strategy.kind == "persistence" and strategy.acceptance_gate:
                attempts += 1
                rec["attempt"] = True
                last = labelled[-1]
                n_val = max(1, int(len(last) * cfg.validation_fraction))
                val = last.iloc[-n_val:]
                train_rows = pd.concat(labelled[:-1] + [last.iloc[:-n_val]], ignore_index=True)
                cand, s = _fit(pipe, train_rows, feats, target)
                total_train += s
                cur = _primary(task, val[target], model.predict(val[feats]))
                new = _primary(task, val[target], cand.predict(val[feats]))
                gain = (new - cur) / abs(cur) if cur else 0.0
                gain = gain if higher else -gain
                if gain >= cfg.min_relative_improvement:
                    model, events = cand, events + 1
                    rec["retrained"] = True
                    reference, baseline, baseline_pred = set_reference(train_rows, val, model)
                    deployed_at = t + 1
                run, run_has_degradation = 0, []                     # start watching afresh after an attempt
            else:
                n_base = max(1, int(len(data) * cfg.baseline_fraction))
                perm = rng.permutation(len(data))
                base_rows, train_rows = data.iloc[perm[:n_base]], data.iloc[perm[n_base:]]
                model, s = _fit(pipe, train_rows, feats, target)
                total_train += s
                events += 1
                attempts += 1
                rec.update(retrained=True, attempt=True)
                reference, baseline, baseline_pred = set_reference(train_rows, base_rows, model)
                deployed_at = t + 1
        per_window.append(rec)

    # ---- metrics
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    pooled = classification_metrics(y, p) if task == "classification" else regression_metrics(y, p)
    sizes = [len(stream.windows[t]) for t in eval_windows]
    offsets = np.cumsum([0] + sizes)

    def pooled_primary(sel):
        if not sel:
            return None
        yy = np.concatenate([y[offsets[k]:offsets[k + 1]] for k in sel])
        pp = np.concatenate([p[offsets[k]:offsets[k + 1]] for k in sel])
        return _primary(task, yy, pp)

    ds = stream.drift_start
    pre = [k for k, t in enumerate(eval_windows) if ds is None or t < ds]
    post = [k for k, t in enumerate(eval_windows) if ds is not None and t >= ds]
    alarms = [r["window"] for r in per_window if r["alarm"]]
    retrains = [r["window"] for r in per_window if r["retrained"]]
    pre_windows = len(pre)
    false_alarms = sum(1 for w_ in alarms if ds is None or w_ < ds) if stream.synthetic else None
    first_alarm = next((w_ for w_ in alarms if ds is not None and w_ >= ds), None)
    series = [r[metric] for r in per_window]

    return {
        "strategy": strategy.key, "strategy_name": strategy.name, "seed": seed, "stream": stream.name,
        "drift_start": ds, "synthetic": stream.synthetic,
        "primary_metric": metric, "higher_is_better": higher,
        "pooled_metrics": pooled,
        "primary_overall": pooled_primary(list(range(len(eval_windows)))),
        "primary_pre_drift": pooled_primary(pre) if ds is not None else None,
        "primary_post_drift": pooled_primary(post) if ds is not None else None,
        "retraining_events": events,
        "retraining_attempts": attempts,
        "retraining_frequency": events / len(eval_windows),
        "unnecessary_updates": sum(1 for w_ in retrains if ds is None or w_ < ds) if stream.synthetic else None,
        "training_seconds": round(total_train, 4),
        "performance_stability_std": float(np.std(series)),
        "alarms": len(alarms) if strategy.kind == "persistence" else None,
        "detection_delay_windows": (first_alarm - ds) if (first_alarm is not None and strategy.kind == "persistence") else None,
        "drift_detected": (first_alarm is not None) if (ds is not None and strategy.kind == "persistence") else None,
        "false_alarms": false_alarms if strategy.kind == "persistence" else None,
        "false_alarm_rate": (false_alarms / pre_windows if pre_windows else 0.0)
        if (strategy.kind == "persistence" and stream.synthetic) else None,
        "evaluated_windows": len(eval_windows),
        "per_window": per_window,
    }


# =====================================================================================
# Aggregation over seeds
# =====================================================================================
SUMMARY_FIELDS = ["primary_overall", "primary_pre_drift", "primary_post_drift", "retraining_events",
                  "retraining_attempts", "retraining_frequency", "unnecessary_updates", "training_seconds",
                  "performance_stability_std", "detection_delay_windows", "false_alarm_rate", "alarms"]


def _mean_ci(values: list[float], level: float = 0.95) -> dict[str, Any]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return {"mean": None, "std": None, "ci_low": None, "ci_high": None, "n": 0}
    m, s = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    if len(v) < 2:  # one repetition: no variability estimate, so no confidence interval
        return {"mean": m, "std": None, "ci_low": None, "ci_high": None, "n": 1}
    if s > 0:
        h = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * s / math.sqrt(len(v)))
    else:
        h = 0.0
    return {"mean": m, "std": s, "ci_low": m - h, "ci_high": m + h, "n": int(len(v))}


def aggregate(runs: list[dict]) -> list[dict]:
    out = []
    for (stream, key), grp in pd.DataFrame(runs).groupby(["stream", "strategy"], sort=False):
        g = grp.to_dict("records")
        row = {"stream": stream, "strategy": key, "strategy_name": g[0]["strategy_name"],
               "primary_metric": g[0]["primary_metric"], "higher_is_better": g[0]["higher_is_better"], "seeds": len(g),
               "drift_start": g[0].get("drift_start"), "synthetic": g[0].get("synthetic", True)}
        for f in SUMMARY_FIELDS:
            row[f] = _mean_ci([r[f] for r in g])
        det = [r["drift_detected"] for r in g if r["drift_detected"] is not None]
        row["detection_rate"] = (sum(det) / len(det)) if det else None
        # mean per-window curve
        curves = np.array([[w[g[0]["primary_metric"]] for w in r["per_window"]] for r in g])
        row["mean_curve"] = [{"window": w["window"], "mean": float(curves[:, i].mean()),
                              "retrain_share": float(np.mean([r["per_window"][i]["retrained"] for r in g]))}
                             for i, w in enumerate(g[0]["per_window"])]
        out.append(row)
    return out


def paired_comparisons(runs: list[dict], challenger: str = "C", baselines: tuple[str, ...] = ("A", "B", "C1", "Cs")) -> list[dict]:
    """Per stream: challenger minus baseline, paired by seed, with a t-based 95 % CI."""
    df = pd.DataFrame(runs)
    out = []
    for stream, g in df.groupby("stream", sort=False):
        ch = g[g.strategy == challenger].set_index("seed")
        if ch.empty:
            continue
        higher = bool(ch["higher_is_better"].iloc[0])
        for b in baselines:
            base = g[g.strategy == b].set_index("seed")
            seeds = sorted(set(ch.index) & set(base.index))
            if not seeds:
                continue
            perf = [(ch.loc[s, "primary_overall"] - base.loc[s, "primary_overall"]) * (1 if higher else -1) for s in seeds]
            post = [((ch.loc[s, "primary_post_drift"] - base.loc[s, "primary_post_drift"]) * (1 if higher else -1))
                    for s in seeds if ch.loc[s, "primary_post_drift"] is not None]
            upd = [ch.loc[s, "retraining_events"] - base.loc[s, "retraining_events"] for s in seeds]
            out.append({"stream": stream, "challenger": challenger, "baseline": b,
                        "performance_gain": _mean_ci(perf), "post_drift_gain": _mean_ci(post) if post else None,
                        "update_difference": _mean_ci(upd),
                        "note": "gain > 0 means the challenger performed better (for RMSE: lower error)"})
    return out


# =====================================================================================
# Running a suite
# =====================================================================================
def run_suite(stream_factory: Callable[[int], list[Stream]], seeds: list[int], strategies: list[StrategySpec],
              cfg: SimulationConfig, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    runs = []
    for seed in seeds:
        for stream in stream_factory(seed):
            for s in strategies:
                if progress:
                    progress(f"seed {seed} · {stream.name} · {s.key}")
                runs.append(simulate(stream, s, cfg, seed))
    return {
        "runs": runs,
        "summary": aggregate(runs),
        "comparisons": paired_comparisons(runs) if any(r["strategy"] == "C" for r in runs) else [],
        "config": {"simulation": _cfg_dict(cfg),
                   "strategies": [{**asdict(s), "evidence": list(s.evidence)} for s in strategies], "seeds": seeds},
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }


def _cfg_dict(cfg: SimulationConfig) -> dict:
    return asdict(cfg)
