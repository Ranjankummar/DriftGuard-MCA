"""
Run the DriftGuard research experiments and save real results.

    python scripts/run_experiments.py --suite synthetic            (about 5-10 minutes)
    python scripts/run_experiments.py --suite electricity          (needs internet once, or data/real/electricity.csv)
    python scripts/run_experiments.py --suite all

Options: --seeds 11 12 13 14 15   --persistence 3   --period 5   --quick (2 seeds, fewer streams)

Outputs (research/results/<suite>/):
    results.json      full results: config, every run, per-window curves, summaries, comparisons
    summary.csv       one row per (stream, strategy): mean ± std and 95 % CI of each metric
    comparisons.csv   strategy C vs A / B / C1 / C-strict, paired by seed
    report.md         generated tables with the exact configuration used
Synthetic results are labelled "synthetic controlled experiment"; Electricity results "real-world".
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import sklearn  # noqa: E402

from app.ml.experiments import (  # noqa: E402
    SimulationConfig, Stream, default_strategies, run_suite, synthetic_stream,
)
from app.ml.real_data import (  # noqa: E402
    CATEGORICAL, NUMERIC, SOURCE, TARGET, DatasetUnavailable, electricity_windows, load_electricity,
    verify_electricity,
)

SYNTHETIC_DESIGNS = [
    ("classification", "covariate", "stable"), ("classification", "covariate", "sudden"),
    ("classification", "covariate", "gradual"), ("classification", "covariate", "repeated"),
    ("classification", "concept", "sudden"),
    ("regression", "covariate", "stable"), ("regression", "covariate", "sudden"),
    ("regression", "covariate", "gradual"), ("regression", "covariate", "repeated"),
    ("regression", "concept", "sudden"),
]
QUICK_DESIGNS = [("classification", "covariate", "sudden"), ("classification", "concept", "sudden"),
                 ("regression", "covariate", "sudden")]


def _ci_text(x: dict, fmt: str) -> str:
    """'mean [low, high]', or 'mean (1 seed, no CI)' when only one repetition exists."""
    if x["ci_low"] is None:
        return f"{x['mean']:{fmt}} (1 seed, no CI)"
    return f"{x['mean']:{fmt}} [{x['ci_low']:{fmt}}, {x['ci_high']:{fmt}}]"


def fmt(ci, digits=4):
    if not ci or ci.get("mean") is None:
        return "—"
    if ci.get("std") is None:
        return f"{ci['mean']:.{digits}f}"
    return f"{ci['mean']:.{digits}f} ± {ci['std']:.{digits}f}"


def flat_summary(summary):
    rows = []
    for r in summary:
        row = {k: r[k] for k in ("stream", "strategy", "strategy_name", "primary_metric", "seeds", "detection_rate")}
        for k, v in r.items():
            if isinstance(v, dict) and "mean" in v:
                row[f"{k}_mean"], row[f"{k}_std"] = v["mean"], v["std"]
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = v["ci_low"], v["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(out: Path, res: dict, title: str, kind: str, extra: str = "") -> None:
    s = res["summary"]
    lines = [f"# {title}", "", f"*{kind}* — generated {res['created_at']} by `scripts/run_experiments.py`. ",
             f"Seeds: {res['config']['seeds']} · runtime {res['runtime_seconds']} s · scikit-learn {sklearn.__version__}", ""]
    if extra:
        lines += [extra, ""]
    lines += ["## Results by stream", "",
              "Mean ± standard deviation over seeds. Primary metric: macro F1 (classification, higher is better) or "
              "RMSE (regression, lower is better). *Delay* = windows from drift onset to the first persistent alarm. "
              "*FA rate* = alarms per pre-drift window. *Unnecessary* = model updates before any drift existed.", ""]
    for stream in dict.fromkeys(r["stream"] for r in s):
        rows = [r for r in s if r["stream"] == stream]
        lines += [f"### {stream}", "",
                  "| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            det = "—" if r["detection_rate"] is None else f"{r['detection_rate']:.0%}"
            lines.append(f"| {r['strategy_name']} | {fmt(r['primary_overall'])} | {fmt(r['primary_post_drift'])} | "
                         f"{fmt(r['retraining_events'], 1)} | {fmt(r['retraining_attempts'], 1)} | {fmt(r['unnecessary_updates'], 1)} | "
                         f"{fmt(r['training_seconds'], 2)} | {fmt(r['performance_stability_std'])} | "
                         f"{fmt(r['detection_delay_windows'], 1)} | {det} | {fmt(r['false_alarm_rate'], 3)} |")
        lines.append("")
    lines += ["## Paired comparison: strategy C against each baseline", "",
              "Differences are C minus baseline, paired by seed, with a t-based 95 % confidence interval. "
              "Performance gain > 0 means C was better (for RMSE: lower error). Update difference < 0 means C retrained less.", "",
              "| Stream | vs | Performance gain [95 % CI] | Update difference [95 % CI] |", "|---|---|---|---|"]
    for c in res["comparisons"]:
        g, u = c["performance_gain"], c["update_difference"]
        lines.append(f"| {c['stream']} | {c['baseline']} | {_ci_text(g, '+.4f')} | {_ci_text(u, '+.1f')} |")
    lines += ["", "## Configuration", "", "```json", json.dumps(res["config"], indent=2, default=str), "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def save(res: dict, out: Path, title: str, kind: str, extra: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    res["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__}
    res["experiment_type"] = kind
    (out / "results.json").write_text(json.dumps(res, default=str), encoding="utf-8")
    flat_summary(res["summary"]).to_csv(out / "summary.csv", index=False)
    rows = []
    for c in res["comparisons"]:
        rows.append({"stream": c["stream"], "challenger": c["challenger"], "baseline": c["baseline"],
                     **{f"performance_gain_{k}": v for k, v in c["performance_gain"].items()},
                     **{f"update_difference_{k}": v for k, v in c["update_difference"].items()}})
    pd.DataFrame(rows).to_csv(out / "comparisons.csv", index=False)
    write_report(out, res, title, kind, extra)
    print(f"Saved {out.relative_to(ROOT).as_posix()}/ (results.json, summary.csv, comparisons.csv, report.md)")


def run_synthetic(a, strategies, cfg):
    designs = QUICK_DESIGNS if a.quick else SYNTHETIC_DESIGNS
    factory = lambda seed: [synthetic_stream(t, p, k, seed) for t, k, p in designs]  # noqa: E731
    res = run_suite(factory, a.seeds, strategies, cfg, progress=lambda m: print("  ", m, flush=True))
    res["config"]["streams"] = [{"task": t, "kind": k, "pattern": p, "windows": 30, "window_size": 300, "drift_start": 10}
                                for t, k, p in designs]
    save(res, ROOT / "research" / "results" / ("synthetic_quick" if a.quick else "synthetic"),
         "Synthetic controlled drift experiments", "synthetic controlled experiment")


def run_electricity(a, strategies, cfg):
    cache = ROOT / "data" / "real" / "electricity.csv"
    try:
        df = load_electricity(cache)
    except DatasetUnavailable as e:
        print(f"Electricity experiment skipped: {e}")
        return
    report = verify_electricity(df)
    for c in report["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    if not report["ok"]:
        print("Dataset verification failed; experiment NOT run.")
        return
    windows = electricity_windows(df)
    print(f"  {len(windows)} weekly windows of 336 rows; naive previous-label accuracy {report['naive_previous_label_accuracy']:.3f}")
    stream = lambda seed: [Stream("electricity/weekly", "classification", windows, NUMERIC, CATEGORICAL, TARGET,  # noqa: E731
                                  None, None, False, "OpenML 151, weekly windows, chronological")]
    ecfg = SimulationConfig(initial_windows=4, train_windows=4, algorithm="random_forest", drift=cfg.drift,
                            performance=cfg.performance)
    strategies = default_strategies(period=4, persistence=a.persistence)
    res = run_suite(stream, a.seeds, strategies, ecfg, progress=lambda m: print("  ", m, flush=True))
    res["dataset_verification"] = report
    extra = (f"Source: {SOURCE}\n\nNo ground truth for drift exists in real data, so detection delay and false-alarm "
             f"rate are not reported. Seeds change only the model's randomness (the data order is fixed). "
             f"Context: always predicting the previous label scores {report['naive_previous_label_accuracy']:.3f} "
             "accuracy because labels are autocorrelated (Žliobaitė 2013).")
    save(res, ROOT / "research" / "results" / "electricity", "Real-world experiment: OpenML Electricity", "real-world experiment", extra)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=["synthetic", "electricity", "all"], default="synthetic")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    p.add_argument("--persistence", type=int, default=3)
    p.add_argument("--period", type=int, default=5)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.seeds = a.seeds[:2]
    strategies = default_strategies(period=a.period, persistence=a.persistence)
    cfg = SimulationConfig()
    if a.suite in ("synthetic", "all"):
        print("Synthetic suite:")
        run_synthetic(a, strategies, cfg)
    if a.suite in ("electricity", "all"):
        print("Electricity suite:")
        run_electricity(a, strategies, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
