"""
Validate a model and datasets from the command line (the same checks the web app runs).

Examples (from the project root):
    python scripts/validate_inputs.py --model data/sample/classification/baseline_model.joblib ^
        --reference data/sample/classification/reference.csv ^
        --new data/sample/classification/new_stable.csv --target default

    python scripts/validate_inputs.py --model data/sample/classification/baseline_model.joblib ^
        --reference data/sample/classification/reference.csv ^
        --new data/sample/invalid_examples/missing_values.csv --target default

Add --json to print the full machine-readable result.
Exit code: 0 = valid (possibly with warnings), 1 = invalid.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_validation import read_csv_file, validate_analysis_inputs  # noqa: E402
from app.ml.model_loader import load_and_inspect  # noqa: E402
from app.ml.validation_report import ValidationFailed, ValidationReport  # noqa: E402

ICON = {"error": "[ERROR]  ", "warning": "[WARNING]", "info": "[info]   "}


def show(title: str, report: ValidationReport) -> None:
    print(f"\n-- {title}: {report.status.upper()}")
    for i in report.issues:
        print(f"   {ICON[i.severity]} {i.code}: {i.message}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--new", required=True, type=Path)
    p.add_argument("--target", help="label column, if the new dataset has labels")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    try:
        model, info, model_report = load_and_inspect(a.model)
    except ValidationFailed as e:
        print(f"MODEL REJECTED [{e.code}]: {e.message}")
        return 1
    show("Model", model_report)
    if info is None:
        return 1
    print(f"   -> {info.final_estimator} ({info.task_type}), {info.n_features} features, "
          f"pipeline={info.is_pipeline}, probabilities={info.supports_predict_proba}")

    frames = {}
    for role, path in (("reference", a.reference), ("new", a.new)):
        try:
            frames[role], read_report = read_csv_file(path)
        except ValidationFailed as e:
            print(f"\n{role.upper()} FILE REJECTED [{e.code}]: {e.message}")
            return 1
        if read_report.issues:
            show(f"{role} file", read_report)

    result = validate_analysis_inputs(model, info, frames["reference"], frames["new"], a.target)
    for name, rep in result.reports.items():
        show(name.replace("_", " ").title(), rep)

    print("\n" + "=" * 60)
    print("RESULT:", "VALID" if result.is_valid else "INVALID",
          f"({sum(len(r.errors) for r in result.reports.values())} errors, "
          f"{sum(len(r.warnings) for r in result.reports.values())} warnings)")
    if result.feature_types:
        print("Feature types:", result.feature_types)
    if a.json:
        print(json.dumps({"model": model_report.to_dict(), "model_info": info.to_dict(),
                          "inputs": result.to_dict()}, indent=2, default=str))
    return 0 if result.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
