"""
Train, save and verify the baseline models.

Usage (from the project root, backend virtual environment active; run
generate_sample_data.py first):
    python scripts/train_baseline.py                    # both tasks
    python scripts/train_baseline.py --task regression

For each task this script:
  1. loads data/sample/<task>/development.csv
  2. splits it 60/20/20, picks the best of 3 algorithms on the validation set,
     refits on train+validation, scores once on the untouched test set
  3. saves  baseline_model.joblib + baseline_model.metadata.json
            train.csv      (rows the model was fitted on)
            reference.csv  (held-out test rows = DriftGuard's reference dataset)
  4. VERIFIES: reloads the .joblib file and checks predictions are identical
  5. Sanity check: scores the model on each labelled new_*.csv scenario file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.baseline_training import build_metadata, save_model, train_baseline  # noqa: E402
from app.ml.performance_evaluation import PRIMARY_METRIC, evaluate_model  # noqa: E402
from app.ml.synthetic_data import SCENARIOS, TASKS  # noqa: E402


def fmt(metrics: dict) -> str:
    return "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())


def run(task: str, seed: int) -> None:
    spec = TASKS[task]
    folder = ROOT / "data" / "sample" / task
    dev_path = folder / "development.csv"
    if not dev_path.exists():
        sys.exit(f"{dev_path} not found. Run scripts/generate_sample_data.py first.")

    print(f"\n{'=' * 78}\n[{task}] {spec.name}  (target: {spec.target})\n{'=' * 78}")
    df = pd.read_csv(dev_path)
    result = train_baseline(df, target=spec.target, task_type=task, numeric=spec.numeric_features,
                            categorical=spec.categorical_features, seed=seed)

    print(f"Split: train={len(result.splits.train)}  validation={len(result.splits.validation)}  "
          f"test/reference={len(result.splits.test)}")
    metric, _ = PRIMARY_METRIC[task]
    print(f"\nModel selection (validation set, criterion: {metric})")
    for row in result.selection_table:
        mark = "  <- selected" if row["algorithm"] == result.selected_algorithm else ""
        print(f"  {row['algorithm']:20s} {fmt({k: v for k, v in row.items() if k != 'algorithm'})}{mark}")
    print(f"\nFinal model ({result.selected_algorithm}, refit on train+validation) on held-out test set:")
    print("  " + fmt(result.test_metrics))

    # ---- save ----
    meta = build_metadata(result, task_name=spec.name, task_type=task, target=spec.target,
                          numeric=spec.numeric_features, categorical=spec.categorical_features,
                          seed=seed, data_source="synthetic (app/ml/synthetic_data.py)")
    model_path = folder / "baseline_model.joblib"
    save_model(result.pipeline, meta, model_path)
    pd.concat([result.splits.train, result.splits.validation]).to_csv(folder / "train.csv", index=False)
    result.splits.test.to_csv(folder / "reference.csv", index=False)

    # ---- verify the saved file ----
    reloaded = joblib.load(model_path)
    X_ref = result.splits.test[spec.features]
    # Floats are compared with a tiny tolerance (rounding), labels exactly.
    if task == "classification":
        same = np.array_equal(reloaded.predict(X_ref), result.pipeline.predict(X_ref)) and np.allclose(
            reloaded.predict_proba(X_ref), result.pipeline.predict_proba(X_ref), rtol=1e-9, atol=1e-12)
    else:
        same = np.allclose(reloaded.predict(X_ref), result.pipeline.predict(X_ref), rtol=1e-9, atol=1e-9)
    reloaded_metrics = evaluate_model(reloaded, X_ref, result.splits.test[spec.target], task)
    same = same and all(
        np.isclose(reloaded_metrics[k], v) for k, v in result.test_metrics.items() if v is not None)
    if not same:
        sys.exit("VERIFICATION FAILED: reloaded model gives different predictions")
    print(f"\nSaved {model_path.relative_to(ROOT).as_posix()} — reload verified "
          f"(identical predictions on {len(X_ref)} reference rows)")

    # ---- sanity check of the drift scenarios ----
    print("\nScenario sanity check (synthetic data; NOT research results):")
    sanity = {"reference": result.test_metrics}
    for scenario in SCENARIOS:
        new = pd.read_csv(folder / f"new_{scenario}.csv")
        sanity[scenario] = evaluate_model(reloaded, new[spec.features], new[spec.target], task)
    for name, m in sanity.items():
        print(f"  {name:30s} {fmt(m)}")
    (folder / "baseline_sanity_check.json").write_text(json.dumps({
        "note": "Baseline model scored on synthetic scenario files to confirm the generator "
                "behaves as designed. Synthetic controlled data; not research findings.",
        "model": model_path.name, "metrics": sanity}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=list(TASKS), help="train only one task")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for task in [args.task] if args.task else list(TASKS):
        run(task, args.seed)


if __name__ == "__main__":
    main()
