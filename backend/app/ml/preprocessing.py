"""
Feature preparation — deliberately minimal.

Principle: DriftGuard must NOT silently change data in ways that alter predictions.
So it never imputes, scales, encodes or casts feature values itself. Preprocessing
belongs to the uploaded model (ideally a scikit-learn Pipeline, which carries its own
scaler/encoder). DriftGuard only:
    * decides which columns are the model's features, and in which order
    * selects those columns (dropping anything else)
    * classifies each feature as numeric or categorical (needed to pick the right
      drift test in Phase 4: KS/PSI for numeric, Chi-square for categorical)
"""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from app.ml.model_loader import ModelInfo


def feature_kind(series: pd.Series) -> str:
    """'numeric' for real numbers/integers, 'categorical' for text, booleans, etc."""
    if is_bool_dtype(series) or not is_numeric_dtype(series):
        return "categorical"
    return "numeric"


def feature_kinds(df: pd.DataFrame, features: list[str]) -> dict[str, str]:
    return {f: feature_kind(df[f]) for f in features}


def resolve_features(info: ModelInfo, reference_df: pd.DataFrame, target: str | None) -> list[str] | None:
    """
    The model's input columns, in the order the model expects.
    1. If the model stored its feature names (trained on a DataFrame) -> use them exactly.
    2. Otherwise fall back to the reference dataset's columns (minus the target), but
       only if their count matches what the model expects. Returns None if impossible.
    """
    if info.feature_names:
        return list(info.feature_names)
    candidates = [c for c in reference_df.columns if c != target]
    if info.n_features is not None and len(candidates) != info.n_features:
        return None
    return candidates


def prepare_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select the feature columns in model order. Values are NOT modified."""
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    return df.loc[:, features].copy()
