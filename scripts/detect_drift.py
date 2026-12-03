"""
Run drift detection from the command line.

    python scripts/detect_drift.py --model data/sample/classification/baseline_model.joblib ^
        --reference data/sample/classification/reference.csv ^
        --new data/sample/classification/new_covariate_drift.csv

Options: --alpha 0.05  --no-correction  --no-multivariate  --json out.json
Inputs are validated first (Phase 3); drift runs only on valid inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_validation import read_csv_file, validate_analysis_inputs  # noqa: E402
from app.ml.drift_detection import DriftConfig, detect_drift  # noqa: E402
from app.ml.model_loader import load_and_inspect  # noqa: E402
from app.ml.validation_report import ValidationFailed  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--new", required=True, type=Path)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--no-correction", action="store_true")
    p.add_argument("--no-multivariate", action="store_true")
    p.add_argument("--json", type=Path, help="write the full result to this file")
    a = p.parse_args()

    try:
        model, info, _ = load_and_inspect(a.model)
        ref, _ = read_csv_file(a.reference)
        new, _ = read_csv_file(a.new)
    except ValidationFailed as e:
        print(f"Input rejected [{e.code}]: {e.message}")
        return 1
    if info is None:
        print("Model is not usable.")
        return 1
    v = validate_analysis_inputs(model, info, ref, new, target=None)
    if not v.is_valid:
        print("Inputs failed validation; run scripts/validate_inputs.py for details.")
        return 1

    cfg = DriftConfig(alpha=a.alpha, correction="none" if a.no_correction else "holm",
                      multivariate_check=not a.no_multivariate)
    res = detect_drift(ref, new, v.features, v.feature_types, cfg)

    print(f"\n{'feature':18s} {'type':11s} {'test':18s} {'stat':>8s} {'p':>9s} {'adj p':>9s} {'PSI':>7s}  status")
    print("-" * 105)
    for f in res.features:
        fmt = lambda x, d=3: "-" if x is None else ("<0.001" if 0 < x < 0.001 else f"{x:.{d}f}")  # noqa: E731
        stat = "-" if f.statistic is None else f"{f.statistic:.3f}" if f.statistic < 100 else f"{f.statistic:.1f}"
        print(f"{f.feature:18s} {f.feature_type:11s} {f.test:18s} {stat:>8s} {fmt(f.p_value):>9s} "
              f"{fmt(f.adjusted_p_value):>9s} {fmt(f.psi):>7s}  {f.status}")
    print("\nExplanations:")
    for f in res.features:
        print(f" * {f.feature}: {f.explanation}")
        for n in f.notes:
            print(f"     note: {n}")
    print(f"\nDATASET: {res.status.upper()}\n{res.explanation}")
    if res.multivariate.performed:
        print(res.multivariate.explanation)
    if a.json:
        a.json.write_text(json.dumps(res.to_dict(), indent=2, default=str), encoding="utf-8")
        print(f"\nFull result written to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
