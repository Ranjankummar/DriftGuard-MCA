"""
Create deliberately broken files for demonstrating and testing validation.

Usage (after generate_sample_data.py and train_baseline.py):
    python scripts/make_invalid_examples.py

Writes data/sample/invalid_examples/ — each file breaks exactly one rule (see README there).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sklearn.linear_model import LogisticRegression  # noqa: E402

SRC = ROOT / "data" / "sample" / "classification" / "new_stable.csv"
OUT = ROOT / "data" / "sample" / "invalid_examples"

EXAMPLES = {
    "missing_column.csv": "credit_score column removed -> missing_columns (error)",
    "infinite_values.csv": "annual_income contains inf -> infinite_values (error)",
    "text_in_numeric.csv": "credit_score has 'unknown' text -> mixed_type_column (warning) + dtype_mismatch (error)",
    "duplicate_columns.csv": "two columns named 'age' -> duplicate_columns (file rejected)",
    "empty.csv": "zero-byte file -> empty_file (file rejected)",
    "header_only.csv": "header but no rows -> no_rows (error)",
    "malformed.csv": "rows with different numbers of fields -> invalid_csv (file rejected)",
    "unseen_category.csv": "region 'central' never seen in reference -> unseen_categories (warning)",
    "missing_values.csv": "age blank in 30 % of rows -> missing_values (warning); LogisticRegression "
                          "cannot accept blanks -> prediction_failed (error)",
    "wrong_labels.csv": "default is 'yes'/'no' but model classes are 0/1 -> label_mismatch (error)",
    "extra_column.csv": "additional customer_id column -> unexpected_columns (warning, ignored)",
    "small_sample.csv": "only 20 rows -> small_dataset (warning)",
    "not_a_model.joblib": "a dict saved with joblib -> not_a_model (error)",
    "untrained_model.joblib": "LogisticRegression never fitted -> model_not_fitted (error)",
    "corrupt_model.joblib": "random bytes -> corrupt_model_file (file rejected)",
}


def main() -> None:
    if not SRC.exists():
        sys.exit("Run generate_sample_data.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2024)
    base = pd.read_csv(SRC).head(300)

    base.drop(columns=["credit_score"]).to_csv(OUT / "missing_column.csv", index=False)

    d = base.copy()
    d.loc[d.sample(5, random_state=1).index, "annual_income"] = np.inf
    d.to_csv(OUT / "infinite_values.csv", index=False)

    d = base.copy().astype({"credit_score": object})
    d.loc[d.sample(6, random_state=2).index, "credit_score"] = "unknown"
    d.to_csv(OUT / "text_in_numeric.csv", index=False)

    d = base.copy()
    d.insert(1, "age_dup", d["age"])
    d.to_csv(OUT / "duplicate_columns.csv", index=False,
             header=[c if c != "age_dup" else "age" for c in d.columns])

    (OUT / "empty.csv").write_bytes(b"")
    base.head(0).to_csv(OUT / "header_only.csv", index=False)
    (OUT / "malformed.csv").write_text("age,annual_income,credit_score\n40,52000,650\n35,48000\n29,1,2,3,4\n")

    d = base.copy()
    d.loc[d.sample(40, random_state=3).index, "region"] = "central"
    d.to_csv(OUT / "unseen_category.csv", index=False)

    d = base.copy().astype({"age": float})
    d.loc[d.sample(frac=0.3, random_state=4).index, "age"] = np.nan
    d.to_csv(OUT / "missing_values.csv", index=False)

    base.assign(default=np.where(base["default"] == 1, "yes", "no")).to_csv(OUT / "wrong_labels.csv", index=False)
    base.assign(customer_id=np.arange(len(base))).to_csv(OUT / "extra_column.csv", index=False)
    base.head(20).to_csv(OUT / "small_sample.csv", index=False)

    joblib.dump({"weights": [1, 2, 3]}, OUT / "not_a_model.joblib")
    joblib.dump(LogisticRegression(), OUT / "untrained_model.joblib")
    (OUT / "corrupt_model.joblib").write_bytes(rng.bytes(2048))

    lines = ["# Invalid example files", "",
             "Each file is derived from `classification/new_stable.csv` (or is a broken model) and breaks one rule.",
             "Use with model `classification/baseline_model.joblib` and reference `classification/reference.csv`.", "",
             "| File | What is wrong -> expected result |", "|------|------|"]
    lines += [f"| `{k}` | {v} |" for k, v in EXAMPLES.items()]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(EXAMPLES)} example files to {OUT.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
