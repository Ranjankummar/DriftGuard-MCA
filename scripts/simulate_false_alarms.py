"""
Simulation: how often does DriftGuard raise a FALSE drift alarm when nothing changed?

Method (synthetic, controlled): repeatedly draw a reference and a new dataset from the
SAME distribution (no drift), run the per-feature tests, and record whether any feature
is flagged. Compared:
    * statistical alarm, no correction    : any raw p < alpha
    * statistical alarm, Holm correction  : any Holm-adjusted p < alpha
    * DriftGuard decision                 : any feature with status "Drift Detected"
                                            (Holm + PSI practical threshold)

Usage:  python scripts/simulate_false_alarms.py [--reps 300] [--seed 7]
Output: research/results/false_alarm_simulation.json (+ printed table)
Multivariate check is disabled here: it is not part of the Holm family.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.drift_detection import DRIFT, DriftConfig, detect_drift  # noqa: E402
from app.ml.synthetic_data import TASKS, generate_dataset  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson confidence interval for a proportion."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 1000, 5000])
    a = ap.parse_args()
    cfg = DriftConfig(multivariate_check=False)
    rows, t0 = [], time.time()

    for task, spec in TASKS.items():
        for n in a.sizes:
            raw = holm = decision = feature_raw = 0
            for r in range(a.reps):
                base = a.seed * 1_000_000 + n * 1000 + r * 2
                res = detect_drift(generate_dataset(task, n, base), generate_dataset(task, n, base + 1),
                                   spec.features, config=cfg)
                ps = [f.p_value for f in res.features if f.p_value is not None]
                feature_raw += sum(p < cfg.alpha for p in ps)
                raw += any(p < cfg.alpha for p in ps)
                holm += any(f.adjusted_p_value is not None and f.adjusted_p_value < cfg.alpha for f in res.features)
                decision += any(f.status == DRIFT for f in res.features)
            m = len(spec.features)
            rows.append({
                "task": task, "n_per_dataset": n, "features": m, "repetitions": a.reps,
                "per_test_false_positive_rate": round(feature_raw / (a.reps * m), 4),
                "fwer_no_correction": round(raw / a.reps, 4), "fwer_no_correction_ci95": wilson(raw, a.reps),
                "fwer_holm": round(holm / a.reps, 4), "fwer_holm_ci95": wilson(holm, a.reps),
                "false_drift_decision_rate": round(decision / a.reps, 4),
                "false_drift_decision_ci95": wilson(decision, a.reps),
            })
            print(f"{task:15s} n={n:5d}  per-test={rows[-1]['per_test_false_positive_rate']:.3f}  "
                  f"FWER none={rows[-1]['fwer_no_correction']:.3f}  Holm={rows[-1]['fwer_holm']:.3f}  "
                  f"'Drift Detected'={rows[-1]['false_drift_decision_rate']:.3f}")

    out = ROOT / "research" / "results" / "false_alarm_simulation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "experiment": "False alarm rate under no drift (synthetic controlled simulation)",
        "synthetic": True,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"alpha": cfg.alpha, "psi_moderate": cfg.psi_moderate, "min_samples": cfg.min_samples,
                   "seed": a.seed, "repetitions": a.reps, "sizes": a.sizes},
        "theory": "Without correction, FWER = 1-(1-alpha)^m for m independent tests "
                  "(m=7: 0.302, m=6: 0.265). Holm keeps FWER <= alpha.",
        "results": rows, "runtime_seconds": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT).as_posix()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
