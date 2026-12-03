"""
Real-world dataset: OpenML 151 "electricity" (ELEC2), Australian NSW electricity market.

Documented facts (OpenML dataset page and data card; Harries 1999; Žliobaitė 2013):
  * 45,312 instances, 7 May 1996 – 5 December 1998, one every 30 minutes (48 per day)
  * attributes: date, day (nominal, 7 values), period, nswprice, nswdemand, vicprice,
    vicdemand, transfer  (numeric ones normalised to [0, 1]); no missing values
  * target `class` (UP / DOWN): whether the price rose or fell relative to a moving
    average of the last 24 hours
  * labels are strongly autocorrelated: a naive "repeat the previous label" rule reaches
    about 85 % accuracy (Žliobaitė 2013). Accuracy figures must be read with that in mind.

This module never assumes these facts: `verify_electricity` checks each one on the data
actually loaded, and the experiment stops if a check fails.

The data is downloaded with scikit-learn's `fetch_openml` (no extra library) and cached as
`data/real/electricity.csv`. If your network blocks openml.org, download the CSV from
https://www.openml.org/d/151 and save it at that path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OPENML_ID = 151
EXPECTED_COLUMNS = ["date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "class"]
EXPECTED_ROWS = 45312
TARGET = "class"
# `date` is a time index, not a predictor: it would let a model memorise time rather than learn
# price behaviour, and it can never extrapolate to future dates.
NUMERIC = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
CATEGORICAL = ["day"]
SOURCE = ("OpenML dataset 151 'electricity' (https://www.openml.org/d/151); originally ELEC2, "
          "M. Harries, 'Splice-2 comparative evaluation: Electricity pricing', UNSW technical report, 1999.")


class DatasetUnavailable(Exception):
    pass


def load_electricity(cache_path: Path, allow_download: bool = True) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pd.read_csv(cache_path)
    if not allow_download:
        raise DatasetUnavailable(f"{cache_path} not found and downloading is disabled.")
    try:
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    except Exception as exc:  # noqa: BLE001 — network errors vary by platform
        raise DatasetUnavailable(
            "Could not download OpenML dataset 151 (network blocked or offline). Download it manually from "
            f"https://www.openml.org/d/151 and save it as {cache_path}.") from exc
    df = bunch.frame.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def verify_electricity(df: pd.DataFrame) -> dict[str, Any]:
    """Check the documented schema, target and time order. Returns a report; `ok` is False on any failure."""
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add("columns", list(df.columns) == EXPECTED_COLUMNS, f"found {list(df.columns)}")
    add("row count", len(df) == EXPECTED_ROWS, f"{len(df)} rows (expected {EXPECTED_ROWS})")
    if TARGET in df.columns:
        labels = sorted(map(str, df[TARGET].dropna().unique()))
        add("target classes", labels == ["DOWN", "UP"], f"classes {labels}")
        share = df[TARGET].astype(str).value_counts(normalize=True).round(4).to_dict()
    else:
        share = {}
    add("no missing values", not df.isna().any().any(), f"{int(df.isna().sum().sum())} missing cells")
    if "day" in df.columns:
        add("day has 7 values", df["day"].nunique() == 7, f"{df['day'].nunique()} distinct")
    if {"date", "period"} <= set(df.columns):
        order = df["date"].diff().fillna(0)
        same_date = order == 0
        period_up = df["period"].diff().fillna(0) > 0
        chrono = bool((order >= 0).all() and (period_up | ~same_date | (df.index == 0)).all())
        add("chronological order (date, then period)", chrono,
            "rows are ordered by date and, within a date, by period" if chrono else "rows are NOT in time order")
        add("48 periods per day", df["period"].nunique() == 48, f"{df['period'].nunique()} distinct periods")
    numeric_ok = all(df[c].between(0, 1).all() for c in NUMERIC if c in df.columns)
    add("numeric features normalised to [0, 1]", numeric_ok, "all values within [0, 1]" if numeric_ok else "out of range values")

    # context for interpreting accuracy (Žliobaitė 2013): naive persistence of the previous label
    naive = None
    if TARGET in df.columns and len(df) > 1:
        y = df[TARGET].astype(str).to_numpy()
        naive = float(np.mean(y[1:] == y[:-1]))
    # long constant runs in the Victoria columns (documented informally in the literature) are reported, not assumed
    const = {c: int((df[c].diff().fillna(1) == 0).sum()) for c in ("vicprice", "vicdemand", "transfer") if c in df.columns}
    return {"ok": all(c["passed"] for c in checks), "checks": checks, "class_share": share,
            "naive_previous_label_accuracy": naive, "rows_equal_to_previous_value": const, "source": SOURCE}


def electricity_windows(df: pd.DataFrame, window_size: int = 336) -> list[pd.DataFrame]:
    """Weekly windows by default (48 half-hours x 7 days = 336 rows), in time order."""
    from app.ml.experiments import windows_from_frame
    frame = df[NUMERIC + CATEGORICAL + [TARGET]].copy()
    frame["day"] = frame["day"].astype(str)
    frame[TARGET] = frame[TARGET].astype(str)
    return windows_from_frame(frame, window_size)
