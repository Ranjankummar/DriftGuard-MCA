"""
Training a baseline model the methodologically correct way.

Procedure (classic hold-out protocol):

    full labelled data
        ├── 60 % train       -> fit each candidate algorithm
        ├── 20 % validation  -> compare candidates, choose the best one
        └── 20 % test        -> touched ONCE, after the choice, for the final score

    The chosen algorithm is then refitted on train + validation (more data, same
    choice) and evaluated on the untouched test set. The test set never influences
    any decision, so its score is an honest estimate of performance on new data
    from the same distribution.

    That untouched test set is what DriftGuard later uses as the *reference dataset*:
    it represents the training distribution, yet the model never saw it, so the
    reference performance is not inflated.

Every model is a scikit-learn Pipeline (preprocessing + estimator). Saving the whole
pipeline means scaling/encoding is always applied exactly as during training — the
uploaded model carries its own preprocessing.

Note: the synthetic data here is i.i.d. (no time order), so a random stratified split
is valid. Time-ordered data must be split chronologically (used from Phase 7 on).
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.ml.performance_evaluation import PRIMARY_METRIC, evaluate_model


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scale numeric columns; one-hot encode categorical ones. Unknown categories -> all zeros."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",   # any extra column is ignored, never silently used as a feature
    )


def candidate_estimators(task_type: str, seed: int) -> dict:
    # n_jobs=1: parallel tree averaging adds numbers in a varying order, giving ~1e-13
    # differences between identical calls. Single-threaded keeps results bit-for-bit
    # reproducible, which matters for the research experiments.
    if task_type == "classification":
        return {
            "logistic_regression": LogisticRegression(max_iter=2000),
            "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed),
            "random_forest": RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, n_jobs=1, random_state=seed),
        }
    if task_type == "regression":
        return {
            "ridge_regression": Ridge(alpha=1.0),
            "decision_tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=seed),
            "random_forest": RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, n_jobs=1, random_state=seed),
        }
    raise ValueError(f"Unknown task type: {task_type!r}")


@dataclass
class SplitData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def split_data(df: pd.DataFrame, target: str, task_type: str, seed: int,
               val_size: float = 0.2, test_size: float = 0.2) -> SplitData:
    """Random 60/20/20 split, stratified on the label for classification."""
    if not 0 < val_size < 1 or not 0 < test_size < 1 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be in (0,1) and sum to < 1")
    strat = df[target] if task_type == "classification" else None
    rest, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    strat_rest = rest[target] if task_type == "classification" else None
    train, val = train_test_split(
        rest, test_size=val_size / (1 - test_size), random_state=seed, stratify=strat_rest)
    return SplitData(train.copy(), val.copy(), test.copy())


@dataclass
class BaselineResult:
    pipeline: Pipeline
    selected_algorithm: str
    selection_table: list[dict]          # validation scores of every candidate
    test_metrics: dict
    splits: SplitData
    training_seconds: float
    metadata: dict = field(default_factory=dict)


def train_baseline(df: pd.DataFrame, *, target: str, task_type: str, numeric: list[str],
                   categorical: list[str], seed: int = 42) -> BaselineResult:
    features = numeric + categorical
    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from data: {missing}")

    splits = split_data(df, target, task_type, seed)
    X_tr, y_tr = splits.train[features], splits.train[target]
    X_va, y_va = splits.validation[features], splits.validation[target]

    metric, higher_is_better = PRIMARY_METRIC[task_type]

    # 1) model selection on the validation set
    table = []
    for name, est in candidate_estimators(task_type, seed).items():
        pipe = Pipeline([("preprocess", build_preprocessor(numeric, categorical)), ("model", est)])
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        scores = evaluate_model(pipe, X_va, y_va, task_type)
        table.append({"algorithm": name, "fit_seconds": round(fit_s, 3), **scores})

    best = (max if higher_is_better else min)(table, key=lambda r: r[metric])["algorithm"]

    # 2) refit the chosen algorithm on train + validation
    train_full = pd.concat([splits.train, splits.validation])
    final = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("model", clone(candidate_estimators(task_type, seed)[best])),
    ])
    t0 = time.perf_counter()
    final.fit(train_full[features], train_full[target])
    train_s = time.perf_counter() - t0

    # 3) one-time evaluation on the untouched test set
    test_metrics = evaluate_model(final, splits.test[features], splits.test[target], task_type)

    return BaselineResult(final, best, table, test_metrics, splits, round(train_s, 3))


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Short SHA-256 of a DataFrame's contents — proves which exact data was used."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:16]


def build_metadata(result: BaselineResult, *, task_name: str, task_type: str, target: str,
                   numeric: list[str], categorical: list[str], seed: int,
                   data_source: str) -> dict:
    model = result.pipeline.named_steps["model"]
    train_full = pd.concat([result.splits.train, result.splits.validation])
    meta = {
        "model_name": f"{task_name}_baseline",
        "task_name": task_name,
        "task_type": task_type,
        "algorithm": result.selected_algorithm,
        "estimator_class": type(model).__name__,
        "target": target,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": numeric + categorical,
        "classes": [int(c) if hasattr(c, "item") else c for c in getattr(model, "classes_", [])] or None,
        "supports_predict_proba": hasattr(result.pipeline, "predict_proba"),
        "random_seed": seed,
        "data_source": data_source,
        "split_protocol": "random stratified 60/20/20 (train/validation/test); refit on train+validation",
        "rows": {"train": len(result.splits.train), "validation": len(result.splits.validation),
                 "test_reference": len(result.splits.test), "fit_total": len(train_full)},
        "data_fingerprints": {"fit_data": dataframe_fingerprint(train_full),
                              "reference_test": dataframe_fingerprint(result.splits.test)},
        "model_selection": {"criterion": PRIMARY_METRIC[task_type][0] + " on validation set",
                            "candidates": result.selection_table},
        "test_metrics": result.test_metrics,
        "training_seconds": result.training_seconds,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    result.metadata = meta
    return meta


def save_model(pipeline: Pipeline, metadata: dict, model_path: Path) -> Path:
    """Save the pipeline (.joblib) and its metadata (.json, same name)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)  # compressed: forests are large on disk
    meta_path = model_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path
