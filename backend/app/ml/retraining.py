"""
Candidate model retraining — designed to make data leakage impossible by construction.

Step order (the order IS the protection):

  1. COLLECT   labelled rows only (rows without a label cannot be used to learn or test)
  2. SPLIT     the NEW labelled data FIRST:
                 test        30 %  -> locked away; used once, for the final comparison
                 validation  20 %  -> used only to choose the candidate
                 train       50 %
               chronological (last rows = test) for time-ordered data, otherwise random
               (stratified by class). From the reference labels, 20 % is held out as an
               "old data" check; the rest may be used for training.
  3. SELECT    try each (data strategy x algorithm); fit on train, score on validation
                 data strategies: new_only  — learn only the current situation
                                  combined  — reference + new (more data, mixed regimes)
                 algorithms:      the CURRENT model's architecture (sklearn.clone) +
                                  standard candidates (logistic/ridge, tree, forest)
  4. REFIT     the winner on train + validation
  5. COMPARE   existing vs candidate on the untouched test set (model_comparison.py)

The test set never influences fitting or selection. The existing model is never modified.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.baseline_training import candidate_estimators, dataframe_fingerprint
from app.ml.model_comparison import ComparisonConfig, ComparisonResult, compare_models
from app.ml.model_loader import ModelInfo
from app.ml.performance_evaluation import PRIMARY_METRIC, evaluate_model


class RetrainingError(Exception):
    """Retraining cannot proceed; the message is safe to show to users."""


@dataclass(frozen=True)
class RetrainingConfig:
    split_method: Literal["random", "chronological"] = "random"
    time_column: str | None = None          # for chronological splits; None = file row order
    test_fraction: float = 0.30             # of the new labelled data
    validation_fraction: float = 0.20       # of the new labelled data
    reference_check_fraction: float = 0.20  # of the reference labelled data (old-data check)
    data_strategies: tuple[str, ...] = ("new_only", "combined")
    include_current_architecture: bool = True
    standard_algorithms: bool = True
    min_test_rows: int = 100
    min_train_rows: int = 100
    random_seed: int = 42
    comparison: ComparisonConfig = field(default_factory=ComparisonConfig)

    def __post_init__(self):
        if self.split_method not in ("random", "chronological"):
            raise ValueError("split_method must be 'random' or 'chronological'")
        if not (0 < self.test_fraction < 1 and 0 < self.validation_fraction < 1
                and self.test_fraction + self.validation_fraction < 0.9):
            raise ValueError("test_fraction + validation_fraction must leave at least 10 % for training")
        if not 0 <= self.reference_check_fraction < 1:
            raise ValueError("reference_check_fraction must be in [0, 1)")
        if not set(self.data_strategies) <= {"new_only", "combined"} or not self.data_strategies:
            raise ValueError("data_strategies must be a non-empty subset of {'new_only', 'combined'}")
        if not (self.include_current_architecture or self.standard_algorithms):
            raise ValueError("at least one source of candidate algorithms is required")


@dataclass
class DataSplit:
    train_new: pd.DataFrame
    validation_new: pd.DataFrame
    test: pd.DataFrame
    reference_train: pd.DataFrame
    reference_check: pd.DataFrame
    method: str
    dropped_unlabelled: dict[str, int]


@dataclass
class RetrainingResult:
    task_type: str
    chosen_algorithm: str
    chosen_data_strategy: str
    training_seconds: float
    data: dict[str, Any]
    selection_table: list[dict]
    leakage_checks: list[dict]
    comparison: ComparisonResult
    candidate_metadata: dict
    limitations: list[str]
    model: Any = field(default=None, repr=False)            # the fitted candidate (not serialised)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("model", None)
        return d


# =====================================================================================
# 1–2. Collect and split
# =====================================================================================
def _labelled(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, int]:
    if target not in df.columns:
        return df.iloc[0:0], len(df)
    mask = df[target].notna()
    return df.loc[mask], int((~mask).sum())


def _can_stratify(y: pd.Series) -> bool:
    counts = y.value_counts()
    return len(counts) >= 2 and counts.min() >= 2


def split_for_retraining(reference: pd.DataFrame, new: pd.DataFrame, target: str, task_type: str,
                         cfg: RetrainingConfig) -> DataSplit:
    new_l, dropped_new = _labelled(new, target)
    ref_l, dropped_ref = _labelled(reference, target)
    n = len(new_l)
    n_test = int(round(n * cfg.test_fraction))
    n_val = int(round(n * cfg.validation_fraction))
    if n_test < cfg.min_test_rows:
        raise RetrainingError(f"Only {n} labelled new rows: the independent test set would have {n_test} rows "
                              f"(minimum {cfg.min_test_rows}). Collect more labelled data.")
    if n - n_test - n_val < cfg.min_train_rows and "combined" not in cfg.data_strategies:
        raise RetrainingError(f"Too few labelled new rows left for training ({n - n_test - n_val}).")

    if cfg.split_method == "chronological":
        if cfg.time_column:
            if cfg.time_column not in new_l.columns:
                raise RetrainingError(f"Time column '{cfg.time_column}' not found in the new data.")
            t = new_l[cfg.time_column]
            if not pd.api.types.is_numeric_dtype(t):
                t = pd.to_datetime(t, errors="coerce")
                if t.isna().any():
                    raise RetrainingError(f"Time column '{cfg.time_column}' has values that are not dates or numbers.")
            ordered = new_l.assign(_t=t.to_numpy()).sort_values("_t", kind="stable").drop(columns="_t")
        else:
            ordered = new_l                                   # file order = time order
        test = ordered.iloc[n - n_test:]
        val = ordered.iloc[n - n_test - n_val:n - n_test]
        train = ordered.iloc[:n - n_test - n_val]
        method = f"chronological ({'by ' + cfg.time_column if cfg.time_column else 'file row order'}): " \
                 "oldest rows train, then validation, newest rows test"
    else:
        strat = new_l[target] if task_type == "classification" and _can_stratify(new_l[target]) else None
        rest, test = train_test_split(new_l, test_size=n_test, random_state=cfg.random_seed, stratify=strat)
        strat2 = rest[target] if strat is not None and _can_stratify(rest[target]) else None
        train, val = train_test_split(rest, test_size=n_val, random_state=cfg.random_seed, stratify=strat2)
        method = "random" + (" (stratified by class)" if strat is not None else "")

    if len(ref_l) and cfg.reference_check_fraction > 0:
        k = int(round(len(ref_l) * cfg.reference_check_fraction))
        ref_check = ref_l.sample(n=k, random_state=cfg.random_seed) if k else ref_l.iloc[0:0]
        ref_train = ref_l.drop(index=ref_check.index)
    else:
        ref_check, ref_train = ref_l.iloc[0:0], ref_l

    return DataSplit(train.copy(), val.copy(), test.copy(), ref_train.copy(), ref_check.copy(), method,
                     {"new": dropped_new, "reference": dropped_ref})


def leakage_checks(split: DataSplit, features: list[str], target: str, cfg: RetrainingConfig) -> list[dict]:
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    a, b, c = (set(split.train_new.index), set(split.validation_new.index), set(split.test.index))
    add("new-data splits are disjoint", not (a & b or a & c or b & c),
        f"train {len(a)}, validation {len(b)}, test {len(c)} rows; shared rows: {len(a & c) + len(b & c) + len(a & b)}")
    add("reference training and old-data check are disjoint",
        not set(split.reference_train.index) & set(split.reference_check.index),
        f"{len(split.reference_train)} / {len(split.reference_check)} rows")
    add("target is not a model input", target not in features, f"target '{target}'")

    cols = features + [target]
    fit_rows = pd.concat([split.train_new[cols], split.validation_new[cols], split.reference_train[cols]])
    keys = set(pd.util.hash_pandas_object(fit_rows, index=False))
    dup = int(pd.util.hash_pandas_object(split.test[cols], index=False).isin(keys).sum())
    add("no test row is an exact copy of a training row", dup == 0,
        f"{dup} identical rows found" + (" (identical records can occur naturally in low-variety data; "
                                          "review if the number is large)" if dup else ""))
    if cfg.split_method == "chronological" and cfg.time_column:
        tc = cfg.time_column
        fit_max = pd.concat([split.train_new[tc], split.validation_new[tc]]).max()
        add("all training/validation rows are older than all test rows", fit_max <= split.test[tc].min(),
            f"latest training time {fit_max}, earliest test time {split.test[tc].min()}")
    return checks


# =====================================================================================
# 3. Candidate algorithms
# =====================================================================================
def _standard_pipeline(estimator, numeric: list[str], categorical: list[str]) -> Pipeline:
    """Standard candidate: imputation + scaling / one-hot encoding, fitted only on training rows."""
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def candidate_pipelines(current_model: Any, info: ModelInfo, feature_types: dict[str, str], cfg: RetrainingConfig) -> dict:
    out = {}
    current_est = None
    if cfg.include_current_architecture:
        try:
            out[f"current architecture ({info.final_estimator})"] = clone(current_model)
            current_est = current_model.steps[-1][1] if isinstance(current_model, Pipeline) else current_model
        except Exception:  # noqa: BLE001 — some objects cannot be cloned; standard candidates still run
            pass
    if cfg.standard_algorithms:
        num = [f for f, k in feature_types.items() if k == "numeric"]
        cat = [f for f, k in feature_types.items() if k == "categorical"]
        for name, est in candidate_estimators(info.task_type, cfg.random_seed).items():
            # Skip a standard candidate identical to the current model's algorithm and settings.
            if current_est is not None and type(est) is type(current_est) \
                    and est.get_params() == current_est.get_params():
                continue
            out[name] = _standard_pipeline(est, num, cat)
    if not out:
        raise RetrainingError("No candidate algorithm could be prepared.")
    return out


# =====================================================================================
# 4–5. Train, select, refit, compare
# =====================================================================================
def train_candidate(current_model: Any, info: ModelInfo, reference: pd.DataFrame, new: pd.DataFrame,
                    features: list[str], feature_types: dict[str, str], target: str,
                    config: RetrainingConfig | None = None, model_name: str = "model") -> RetrainingResult:
    cfg = config or RetrainingConfig()
    task = info.task_type
    metric, higher = PRIMARY_METRIC[task]
    split = split_for_retraining(reference, new, target, task, cfg)
    leaks = leakage_checks(split, features, target, cfg)
    if not all(c["passed"] for c in leaks if c["check"] != "no test row is an exact copy of a training row"):
        raise RetrainingError("A leakage check failed; retraining stopped. " +
                              "; ".join(c["detail"] for c in leaks if not c["passed"]))

    strategies = [s for s in cfg.data_strategies if s == "new_only" or len(split.reference_train)]
    pipelines = candidate_pipelines(current_model, info, feature_types, cfg)
    X_val, y_val = split.validation_new[features], split.validation_new[target]

    def training_rows(strategy, with_validation=False):
        parts = [split.train_new] + ([split.validation_new] if with_validation else [])
        if strategy == "combined":
            parts.append(split.reference_train)
        return pd.concat(parts)

    table = []
    for strategy in strategies:
        rows = training_rows(strategy)
        if len(rows) < cfg.min_train_rows:
            continue
        for name, pipe in pipelines.items():
            entry = {"data_strategy": strategy, "algorithm": name, "train_rows": len(rows)}
            try:
                t0 = time.perf_counter()
                fitted = clone(pipe).fit(rows[features], rows[target])
                entry["fit_seconds"] = round(time.perf_counter() - t0, 3)
                entry.update({f"validation_{k}": v for k, v in evaluate_model(fitted, X_val, y_val, task).items()})
                entry["score"] = entry[f"validation_{metric}"]
            except Exception as exc:  # noqa: BLE001
                entry["error"] = type(exc).__name__
            table.append(entry)

    valid = [r for r in table if "score" in r and r["score"] is not None]
    if not valid:
        raise RetrainingError("Every candidate failed to train; check the data.")
    best = (max if higher else min)(valid, key=lambda r: r["score"])
    for r in table:
        r["selected"] = r is best

    final_rows = training_rows(best["data_strategy"], with_validation=True)
    t0 = time.perf_counter()
    candidate = clone(pipelines[best["algorithm"]]).fit(final_rows[features], final_rows[target])
    train_s = round(time.perf_counter() - t0, 3)

    comparison = compare_models(
        current_model, candidate, split.test[features], split.test[target], task, info.classes,
        split.reference_check[features] if len(split.reference_check) else None,
        split.reference_check[target] if len(split.reference_check) else None, cfg.comparison)

    def label_info(df):
        if task == "classification" and len(df):
            return {str(k): round(float(v), 4) for k, v in df[target].value_counts(normalize=True).items()}
        return None

    data = {
        "split_method": split.method,
        "data_strategy": best["data_strategy"],
        "rows": {"train_new": len(split.train_new), "validation_new": len(split.validation_new),
                 "test_new": len(split.test), "reference_train": len(split.reference_train),
                 "reference_check": len(split.reference_check), "final_fit": len(final_rows)},
        "dropped_unlabelled": split.dropped_unlabelled,
        "label_share": {"final_fit": label_info(final_rows), "test": label_info(split.test)},
        "fingerprints": {"final_fit": dataframe_fingerprint(final_rows[features + [target]]),
                         "test": dataframe_fingerprint(split.test[features + [target]])},
    }
    limitations = [
        "The test set comes from the NEW data, so it measures performance on the current situation.",
        f"Test set size: {len(split.test)} rows; smaller test sets give wider uncertainty.",
    ]
    if cfg.split_method == "random":
        limitations.append("A random split assumes rows are independent. If the data is time-ordered, use a "
                           "chronological split so the test rows are the most recent.")
    cand_classes = getattr(candidate, "classes_", None)
    if task == "classification" and info.classes is not None and cand_classes is not None \
            and set(map(str, cand_classes)) != set(map(str, info.classes)):
        limitations.append(f"The candidate knows classes {list(map(str, cand_classes))}, the existing model "
                           f"{list(map(str, info.classes))}.")

    final_est = candidate.steps[-1][1] if isinstance(candidate, Pipeline) else candidate
    metadata = {
        "model_name": f"{model_name}_candidate",
        "parent_model": model_name,
        "task_type": task,
        "algorithm": best["algorithm"],
        "estimator_class": type(final_est).__name__,
        "data_strategy": best["data_strategy"],
        "target": target,
        "feature_order": features,
        "classes": [c.item() if hasattr(c, "item") else c for c in cand_classes] if cand_classes is not None else None,
        "split_method": split.method,
        "rows": data["rows"],
        "random_seed": cfg.random_seed,
        "training_seconds": train_s,
        "test_metrics": comparison.candidate_metrics,
        "comparison_decision": comparison.decision,
        "environment": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "candidate",
    }
    return RetrainingResult(task, best["algorithm"], best["data_strategy"], train_s, data, table, leaks,
                            comparison, metadata, limitations, candidate)
