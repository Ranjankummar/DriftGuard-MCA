"""
Generate DriftGuard's synthetic sample data (reproducible).

Usage (from the project root, with the backend virtual environment active):
    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --seed 7        # a different, still reproducible, set

Outputs
-------
data/sample/<task>/
    development.csv                       labelled data used to build the baseline
                                          (split into train/reference by train_baseline.py)
    new_stable.csv                        same distribution  -> nothing should be flagged
    new_covariate_drift.csv               P(X) changed, P(y|X) unchanged
    new_concept_drift.csv                 P(X) unchanged, P(y|X) changed
    new_covariate_and_concept_drift.csv   both changed
    new_covariate_drift_unlabeled.csv     covariate drift, target column removed
data/experiments/<task>/
    stream_<kind>_<pattern>.csv           30 time-ordered windows (column `window`)
    stream_<kind>_<pattern>_truth.csv     ground-truth drift weight per window
data/sample/manifest.json                 seeds, sizes and fingerprints of every file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.baseline_training import dataframe_fingerprint  # noqa: E402
from app.ml.synthetic_data import SCENARIOS, TASKS, generate_dataset, generate_stream  # noqa: E402

DEV_ROWS = 6000
NEW_ROWS = 2000
STREAM = {"n_windows": 30, "window_size": 300}
# (kind, pattern, extra parameters). Drift begins at window 10 in every drifting stream.
STREAM_DESIGNS = [
    ("covariate", "stable", {}),
    ("covariate", "sudden", {"start": 10}),
    ("covariate", "gradual", {"start": 10, "transition": 8}),
    ("covariate", "repeated", {"start": 10, "period": 5}),
    ("concept", "sudden", {"start": 10}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42, help="base random seed (default 42)")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    manifest = {"base_seed": args.seed, "synthetic": True, "files": []}

    def record(path: Path, df, seed: int, **info):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        manifest["files"].append({
            "file": path.relative_to(args.out).as_posix(), "rows": len(df), "columns": list(df.columns),
            "seed": seed, "fingerprint": dataframe_fingerprint(df), **info,
        })
        print(f"  wrote {path.relative_to(ROOT).as_posix():60s} rows={len(df):6d} seed={seed}")

    for t_i, (task, spec) in enumerate(TASKS.items()):
        print(f"\n[{task}] {spec.name}")
        offset = args.seed + 1000 * t_i          # separate seed range per task
        sample_dir = args.out / "sample" / task

        record(sample_dir / "development.csv",
               generate_dataset(task, DEV_ROWS, offset, "stable"), offset, scenario="stable")

        for s_i, scenario in enumerate(SCENARIOS, start=1):
            seed = offset + 100 + s_i
            df = generate_dataset(task, NEW_ROWS, seed, scenario)
            record(sample_dir / f"new_{scenario}.csv", df, seed, scenario=scenario)
            if scenario == "covariate_drift":
                record(sample_dir / "new_covariate_drift_unlabeled.csv", df.drop(columns=[spec.target]),
                       seed, scenario=scenario, note="target removed to simulate missing labels")

        for d_i, (kind, pattern, params) in enumerate(STREAM_DESIGNS, start=1):
            seed = offset + 500 + d_i
            stream, truth = generate_stream(task, seed=seed, pattern=pattern, kind=kind, **STREAM, **params)
            stem = args.out / "experiments" / task / f"stream_{kind}_{pattern}"
            design = {"kind": kind, "pattern": pattern, **STREAM, **params}
            record(stem.with_name(stem.name + ".csv"), stream, seed, stream_design=design)
            record(stem.with_name(stem.name + "_truth.csv"), truth, seed, stream_design=design)

    manifest_path = args.out / "sample" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest: {manifest_path.relative_to(ROOT).as_posix()}  ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
