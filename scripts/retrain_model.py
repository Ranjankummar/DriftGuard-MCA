"""
Train a candidate model and compare it with the existing one. Nothing is replaced.

    python scripts/retrain_model.py --model data/sample/regression/baseline_model.joblib ^
        --reference data/sample/regression/reference.csv ^
        --new data/sample/regression/new_covariate_drift.csv --target energy_kwh

Options: --split chronological [--time-column COL]   --strategy new_only|combined
Writes reports/cli/retrain_<name>/candidate.joblib, candidate.metadata.json, comparison.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.baseline_training import save_model  # noqa: E402
from app.ml.data_validation import read_csv_file, validate_analysis_inputs  # noqa: E402
from app.ml.model_loader import load_and_inspect  # noqa: E402
from app.ml.retraining import RetrainingConfig, RetrainingError, train_candidate  # noqa: E402
from app.ml.validation_report import ValidationFailed  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--new", required=True, type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--split", choices=["random", "chronological"], default="random")
    p.add_argument("--time-column")
    p.add_argument("--strategy", choices=["new_only", "combined"])
    a = p.parse_args()

    try:
        model, info, _ = load_and_inspect(a.model)
        ref, _ = read_csv_file(a.reference)
        new, _ = read_csv_file(a.new)
    except ValidationFailed as e:
        print(f"Input rejected [{e.code}]: {e.message}")
        return 1
    v = validate_analysis_inputs(model, info, ref, new, a.target)
    if not v.is_valid:
        print("Inputs failed validation; run scripts/validate_inputs.py for details.")
        return 1

    cfg = RetrainingConfig(split_method=a.split, time_column=a.time_column,
                           data_strategies=(a.strategy,) if a.strategy else ("new_only", "combined"))
    try:
        r = train_candidate(model, info, ref, new, v.features, v.feature_types, a.target, cfg, a.model.stem)
    except RetrainingError as e:
        print(f"Retraining not possible: {e}")
        return 1

    print(f"\nSplit: {r.data['split_method']}")
    print("Rows:", r.data["rows"])
    print("\nLeakage checks:")
    for c in r.leakage_checks:
        print(f"  [{'PASS' if c['passed'] else 'WARN'}] {c['check']} — {c['detail']}")
    print("\nCandidate selection (validation set from the new data):")
    for s in r.selection_table:
        score = f"{s['score']:.4f}" if "score" in s else s.get("error")
        print(f"  {s['data_strategy']:9s} {s['algorithm'][:44]:44s} {score}{'  <- selected' if s['selected'] else ''}")
    c = r.comparison
    print(f"\nComparison on {c.n_test} independent test rows (existing model unchanged):")
    print(f"  {'metric':18s} {'existing':>10s} {'candidate':>10s} {'change':>9s}")
    for m in c.metric_changes:
        print(f"  {m['metric']:18s} {m['existing']:10.4f} {m['candidate']:10.4f} {m['relative_improvement']:+9.1%}"
              f"  {m['direction']}{'  <- primary' if m['primary'] else ''}")
    for cr in c.criteria:
        print(f"  {cr['id']} [{'PASS' if cr['passed'] else 'FAIL'}] {cr['criterion']} ({cr['detail']})")
    if c.backward_compatibility:
        b = c.backward_compatibility
        print(f"  Old-data check ({b['n']} rows): {b['metric']} {b['existing']:.4f} → {b['candidate']:.4f} "
              f"({b['relative_improvement']:+.1%})")
    print(f"\nDECISION: {c.decision.upper()}  (training time {r.training_seconds}s; "
          f"{r.chosen_algorithm}, {r.chosen_data_strategy})")
    for s in c.reasons:
        print(f"  - {s}")
    for s in c.warnings:
        print(f"  ! {s}")
    print("  The existing model has NOT been replaced. Replacement requires explicit approval.")

    out = ROOT / "reports" / "cli" / f"retrain_{a.new.stem}"
    save_model(r.model, r.candidate_metadata, out / "candidate.joblib")
    (out / "comparison.json").write_text(json.dumps(r.to_dict(), indent=2, default=str), encoding="utf-8")
    print(f"\nSaved candidate and comparison to {out.relative_to(ROOT).as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
