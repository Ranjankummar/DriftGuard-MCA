"""
Full DriftGuard analysis from the command line:
validation -> input drift -> predictions -> performance (when labels are given).

    python scripts/analyze_model.py --model data/sample/classification/baseline_model.joblib ^
        --reference data/sample/classification/reference.csv ^
        --new data/sample/classification/new_concept_drift.csv --target default

    (omit --target to analyse without labels)

Writes reports/cli/<name>/analysis.json and predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_validation import read_csv_file  # noqa: E402
from app.ml.model_loader import load_and_inspect  # noqa: E402
from app.ml.validation_report import ValidationFailed  # noqa: E402
from app.services.analysis_service import run_analysis  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--new", required=True, type=Path)
    p.add_argument("--target")
    p.add_argument("--name", help="output folder name (default: new file name)")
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

    out = run_analysis(model, info, ref, new, a.target)
    if not out.validation.is_valid:
        print("Validation failed:")
        for sec in out.validation.reports.values():
            for i in sec.errors:
                print(f"  [ERROR] {i.code}: {i.message}")
        return 1

    d, pr, pf = out.drift, out.predictions, out.performance
    print(f"\nMODEL       {info.final_estimator} ({info.task_type})")
    print(f"INPUT DRIFT {d.status}  — drifted: {d.drifted_features or 'none'}")
    print(f"PREDICTIONS {pr.status}")
    print(f"            {pr.explanation}")
    for an in pr.anomalies:
        print(f"            anomaly: {an['message']}")
    print(f"PERFORMANCE {pf.status}")
    print(f"            {pf.explanation}")
    if pf.comparison:
        print(f"\n  {'metric':18s} {'reference':>10s} {'new':>10s} {'change':>9s}")
        for c in pf.comparison:
            rel = "" if c["relative_change"] is None else f"{c['relative_change']:+.1%}"
            print(f"  {c['metric']:18s} {c['reference']:10.4f} {c['new']:10.4f} {rel:>9s}  {c['direction']}"
                  + ("  <- primary" if c["primary"] else ""))
    for s in pf.indicators:
        print(f"  indicator: {s}")
    for s in pf.limitations:
        print(f"  limitation: {s}")

    rc = out.recommendation
    print(f"\n{'=' * 70}\nRECOMMENDATION: {rc.status.upper()}  (priority: {rc.priority})\n{rc.headline}")
    print("Reasons:")
    for s in rc.reasons:
        print(f"  - {s}")
    print("Next actions:")
    for s in rc.next_actions:
        print(f"  - {s}")
    print("Risks:")
    for s in rc.risks:
        print(f"  - {s}")
    print("Rules evaluated:")
    for r in rc.rules:
        print(f"  {r['id']} {'YES' if r['result'] else 'no ':3s} {r['question']}")

    folder = ROOT / "reports" / "cli" / (a.name or a.new.stem)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "analysis.json").write_text(json.dumps(out.to_dict(), indent=2, default=str), encoding="utf-8")
    out.prediction_table.to_csv(folder / "predictions.csv", index=False)
    print(f"\nSaved {folder.relative_to(ROOT).as_posix()}/analysis.json and predictions.csv "
          f"(timings: {out.timings})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
