"""
Dataset validation: is each CSV readable and sane, and does it fit the model?

Checks are grouped in layers; each produces a ValidationReport.

    1. read_csv_file             -> file can be parsed (encoding, format, duplicate headers)
    2. validate_dataset          -> structure of one dataset (rows, missing, infinite, types)
    3. validate_compatibility    -> reference vs new vs model (columns, types, categories)
    4. validate_target           -> label column (exists, not a feature, right type/classes)
    5. smoke_test_prediction     -> the model ACTUALLY predicts on a sample of the data

Thresholds are collected in ValidationConfig, each with its reason documented.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from app.ml.model_loader import ModelInfo
from app.ml.preprocessing import feature_kind, feature_kinds, prepare_features, resolve_features
from app.ml.validation_report import ValidationFailed, ValidationReport


@dataclass(frozen=True)
class ValidationConfig:
    # Below this many rows, statistical drift tests have little power -> warn.
    # (Rule of thumb; KS/Chi-square remain computable but often inconclusive.)
    min_rows_warning: int = 50
    # Hard limits protecting server memory for this single-machine prototype.
    max_rows: int = 2_000_000
    max_columns: int = 1_000
    # A column missing more than this share of values is flagged.
    high_missing_ratio: float = 0.20
    # Text column whose values are >= this share numbers is probably a typo'd numeric column.
    mostly_numeric_ratio: float = 0.90
    # Rows used for the prediction smoke test.
    smoke_rows: int = 50
    # A "classification" label with more distinct non-integer values than this looks continuous.
    max_classes_hint: int = 50


DEFAULT_CONFIG = ValidationConfig()


def _examples(values, k: int = 5) -> list:
    return [v.item() if hasattr(v, "item") else v for v in list(values)[:k]]


# =====================================================================================
# 1. Reading
# =====================================================================================
def read_csv_file(path: Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Parse a CSV without altering values. Raises ValidationFailed if unreadable."""
    path = Path(path)
    report = ValidationReport("csv file")
    if not path.is_file():
        raise ValidationFailed("file_not_found", "Dataset file not found.")
    if path.stat().st_size == 0:
        raise ValidationFailed("empty_file", "The CSV file is empty.")

    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            header = next(csv.reader(fh), None)
    except UnicodeDecodeError as exc:
        raise ValidationFailed(
            "invalid_encoding", "The file is not valid UTF-8 text. Save the CSV as UTF-8 and retry.") from exc
    if not header or all(not h.strip() for h in header):
        raise ValidationFailed("no_header", "The CSV has no header row with column names.")

    dupes = sorted({h for h in header if header.count(h) > 1})
    if dupes:
        raise ValidationFailed(
            "duplicate_columns", f"Duplicate column names: {dupes}. Every column needs a unique name.")

    try:
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValidationFailed("empty_file", "The CSV file contains no data.") from exc
    except pd.errors.ParserError as exc:
        raise ValidationFailed(
            "invalid_csv", "The file is not a valid CSV (rows have inconsistent numbers of fields).") from exc

    for col in df.columns:
        if str(col).startswith("Unnamed:"):
            report.add("unnamed_column", "warning",
                       f"Column '{col}' has no name (often a saved row index). It will be ignored "
                       "unless the model expects it.", column=str(col))
        elif str(col) != str(col).strip():
            report.add("column_name_whitespace", "warning",
                       f"Column '{col}' has leading/trailing spaces; names must match the model exactly.",
                       column=str(col))
    return df, report


# =====================================================================================
# 2. One dataset on its own
# =====================================================================================
def validate_dataset(df: pd.DataFrame, role: str, config: ValidationConfig = DEFAULT_CONFIG) -> ValidationReport:
    report = ValidationReport(f"{role} dataset")
    n_rows, n_cols = df.shape
    report.facts = {"rows": int(n_rows), "columns": int(n_cols)}

    if n_cols == 0:
        report.add("no_columns", "error", "The dataset has no columns.")
        return report
    if n_rows == 0:
        report.add("no_rows", "error", "The dataset has a header but no data rows.")
        return report
    if n_rows > config.max_rows:
        report.add("too_many_rows", "error", f"{n_rows:,} rows exceeds the limit of {config.max_rows:,}.")
    if n_cols > config.max_columns:
        report.add("too_many_columns", "error", f"{n_cols} columns exceeds the limit of {config.max_columns}.")
    if n_rows < config.min_rows_warning:
        report.add("small_dataset", "warning",
                   f"Only {n_rows} rows. Statistical drift tests need more data to be reliable "
                   f"(recommended: at least {config.min_rows_warning}); results may be inconclusive.",
                   rows=int(n_rows))

    kinds = feature_kinds(df, list(df.columns))
    report.facts["numeric_columns"] = [c for c, k in kinds.items() if k == "numeric"]
    report.facts["categorical_columns"] = [c for c, k in kinds.items() if k == "categorical"]
    report.facts["missing_cells"] = int(df.isna().sum().sum())

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        if n_missing == n_rows:
            report.add("empty_column", "warning", f"Column '{col}' has no values at all.", column=col)
            continue
        if n_missing:
            ratio = n_missing / n_rows
            sev = "warning" if ratio > config.high_missing_ratio else "info"
            report.add("missing_values", sev,
                       f"Column '{col}' has {n_missing} missing values ({ratio:.1%}). DriftGuard does not "
                       "fill them in; the model's own pipeline decides how they are handled.",
                       column=col, count=n_missing, ratio=round(ratio, 4))

        if is_numeric_dtype(s) and s.dtype != bool:
            n_inf = int(np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).sum())
            if n_inf:
                report.add("infinite_values", "error",
                           f"Column '{col}' contains {n_inf} infinite values (inf). Most models cannot "
                           "handle these; fix them at the source.", column=col, count=n_inf)
        else:
            non_null = s.dropna()
            as_num = pd.to_numeric(non_null, errors="coerce")
            ratio_num = as_num.notna().mean() if len(non_null) else 0
            if config.mostly_numeric_ratio <= ratio_num < 1:
                bad = non_null[as_num.isna()].unique()
                report.add("mixed_type_column", "warning",
                           f"Column '{col}' is mostly numbers but contains text values such as "
                           f"{_examples(bad, 3)}. It will be treated as text, which may break the model.",
                           column=col, examples=_examples(bad))

        if s.nunique(dropna=True) == 1:
            report.add("constant_column", "info", f"Column '{col}' has the same value in every row.", column=col)

    n_dup = int(df.duplicated().sum())
    if n_dup:
        report.add("duplicate_rows", "info", f"{n_dup} rows are exact duplicates of other rows.", count=n_dup)
    return report


# =====================================================================================
# 3. Reference vs new vs model
# =====================================================================================
def validate_compatibility(info: ModelInfo, reference_df: pd.DataFrame, new_df: pd.DataFrame,
                           target: str | None = None) -> tuple[list[str] | None, ValidationReport]:
    report = ValidationReport("model/dataset compatibility")
    features = resolve_features(info, reference_df, target)
    if features is None:
        report.add("feature_count_mismatch", "error",
                   f"The model expects {info.n_features} features but the reference dataset has "
                   f"{len([c for c in reference_df.columns if c != target])} non-target columns, and the "
                   "model has no stored column names to match them.")
        return None, report
    report.facts["features"] = features
    report.facts["feature_source"] = "model" if info.feature_names else "reference dataset column order"

    if target is not None and target in features:
        report.add("target_is_feature", "error",
                   f"'{target}' is one of the model's input features, so it cannot be the target. "
                   "Using it as both would leak the answer into the input.", column=target)

    for role, df in (("reference", reference_df), ("new", new_df)):
        missing = [f for f in features if f not in df.columns]
        if missing:
            report.add("missing_columns", "error",
                       f"The {role} dataset is missing {len(missing)} column(s) the model needs: {', '.join(map(str, missing))}.",
                       dataset=role, columns=missing)
        extra = [c for c in df.columns if c not in features and c != target]
        if extra:
            report.add("unexpected_columns", "warning",
                       f"The {role} dataset has column(s) the model does not use: {extra}. They will be "
                       "ignored.", dataset=role, columns=extra)

    common = [f for f in features if f in reference_df.columns and f in new_df.columns]
    for f in common:
        k_ref, k_new = feature_kind(reference_df[f]), feature_kind(new_df[f])
        if k_ref == "numeric" and k_new == "categorical":
            vals = new_df[f].dropna()
            text_vals = vals[pd.to_numeric(vals, errors="coerce").isna()].astype(str).unique()
            report.add("dtype_mismatch", "error",
                       f"'{f}' is numeric in the reference data but contains text in the new data "
                       f"(e.g. {_examples(text_vals, 3)}).",
                       column=f, reference_type=k_ref, new_type=k_new)
        elif k_ref == "categorical" and k_new == "numeric":
            report.add("dtype_mismatch", "warning",
                       f"'{f}' is text in the reference data but only numbers in the new data. "
                       "Check the values are coded the same way.", column=f,
                       reference_type=k_ref, new_type=k_new)
        elif k_ref == "categorical":
            ref_vals = set(reference_df[f].dropna().astype(str))
            new_vals = new_df[f].dropna().astype(str)
            unseen = new_vals[~new_vals.isin(ref_vals)]
            if len(unseen):
                report.add("unseen_categories", "warning",
                           f"'{f}' has {unseen.nunique()} value(s) never seen in the reference data "
                           f"({_examples(unseen.unique(), 3)}), in {len(unseen) / len(new_df):.1%} of rows. "
                           "The model may handle them poorly.", column=f,
                           unseen_values=_examples(unseen.unique(), 10),
                           affected_ratio=round(len(unseen) / len(new_df), 4))

    if not info.has_builtin_preprocessing:
        text_features = [f for f in common if feature_kind(new_df[f]) == "categorical"
                         or feature_kind(reference_df[f]) == "categorical"]
        if text_features:
            report.add("non_numeric_for_bare_model", "error",
                       f"Feature(s) {text_features} contain text, but the model has no built-in "
                       "preprocessing to encode text. Upload a Pipeline that includes its encoder.",
                       columns=text_features)

    report.facts["feature_types"] = feature_kinds(reference_df, common) if common else {}
    return features, report


# =====================================================================================
# 4. Target / labels
# =====================================================================================
def validate_target(df: pd.DataFrame, target: str | None, info: ModelInfo, role: str,
                    required: bool, config: ValidationConfig = DEFAULT_CONFIG) -> ValidationReport:
    """
    required=True  -> missing target is an error (user said labels exist in this file)
    required=False -> missing target is only a warning (e.g. reference without labels)
    """
    report = ValidationReport(f"{role} target")
    if target is None:
        report.add("labels_not_provided", "info",
                   f"No target column selected for the {role} dataset: performance cannot be measured, "
                   "so any performance degradation cannot be confirmed.")
        report.facts["labels_available"] = False
        return report
    if target not in df.columns:
        report.add("target_missing", "error" if required else "warning",
                   f"Target column '{target}' is not in the {role} dataset.", column=target)
        report.facts["labels_available"] = False
        return report

    y = df[target]
    n_missing = int(y.isna().sum())
    if n_missing == len(y):
        report.add("target_all_missing", "error", f"Target column '{target}' has no values.", column=target)
        report.facts["labels_available"] = False
        return report
    if n_missing:
        report.add("target_missing_values", "warning",
                   f"{n_missing} rows have no label; they will be excluded from performance evaluation "
                   "(but still used for drift and prediction analysis).", column=target, count=n_missing)
    y = y.dropna()
    report.facts.update(labels_available=True, labelled_rows=int(len(y)))

    if info.task_type == "regression":
        if not is_numeric_dtype(y):
            report.add("target_not_numeric", "error",
                       f"The model is a regressor but '{target}' contains non-numeric values.", column=target)
        elif np.isinf(y.to_numpy(dtype=float)).any():
            report.add("target_infinite", "error", f"Target '{target}' contains infinite values.", column=target)
        return report

    # classification
    values = y.unique()
    if is_numeric_dtype(y) and len(values) > config.max_classes_hint and not np.allclose(values, np.round(values)):
        report.add("target_looks_continuous", "error",
                   f"'{target}' has {len(values)} distinct decimal values; it looks like a regression target, "
                   "but the model is a classifier.", column=target)
        return report
    if len(values) < 2:
        report.add("single_class_labels", "warning",
                   f"All labels in the {role} dataset are the same class ({_examples(values, 1)}). "
                   "Some metrics (e.g. ROC-AUC) will be undefined.", column=target)
    if info.classes is not None:
        model_classes = set(info.classes)
        label_set = set(_examples(values, len(values)))
        unknown = label_set - model_classes
        if unknown == label_set:
            hint = ""
            if {str(c) for c in label_set} & {str(c) for c in model_classes}:
                hint = " The values look the same as text — check the column's data type (e.g. '1' vs 1)."
            report.add("label_mismatch", "error",
                       f"None of the labels {sorted(map(str, label_set))[:5]} match the model's classes "
                       f"{sorted(map(str, model_classes))}.{hint}", column=target)
        elif unknown:
            report.add("unknown_labels", "warning",
                       f"Labels {sorted(map(str, unknown))} were never seen by the model; it can never "
                       "predict them correctly.", column=target, unknown=sorted(map(str, unknown)))
    return report


# =====================================================================================
# 5. Prediction smoke test
# =====================================================================================
def smoke_test_prediction(model: Any, info: ModelInfo, df: pd.DataFrame, features: list[str], role: str,
                          config: ValidationConfig = DEFAULT_CONFIG) -> ValidationReport:
    """
    Rather than guessing whether the model copes with this data (missing values,
    unseen categories ...), ask it: predict on the first rows PLUS rows that contain
    missing values, because those are the most likely to fail.
    """
    report = ValidationReport(f"{role} prediction test")
    X = prepare_features(df, features)
    has_nan = X.isna().any(axis=1)
    complete = X[~has_nan].head(config.smoke_rows)
    nan_rows = X[has_nan].head(config.smoke_rows)
    report.facts["rows_tested"] = int(len(complete) + len(nan_rows))

    # (a) complete rows: if these fail, the problem is the data format itself
    if len(complete):
        try:
            model.predict(complete)
        except Exception as exc:  # noqa: BLE001 — any failure must become a clear message
            report.add("prediction_failed", "error",
                       f"The model could not make predictions on this data ({type(exc).__name__}). "
                       "Check column types and that the data matches the training format.",
                       error_type=type(exc).__name__)
            return report
    # (b) rows with blanks: tested separately so the cause is reported precisely
    if len(nan_rows):
        try:
            model.predict(nan_rows)
        except Exception as exc:  # noqa: BLE001
            report.add("prediction_failed_missing_values", "error",
                       f"The model cannot handle missing values ({type(exc).__name__}): "
                       f"{int(has_nan.sum())} rows contain blanks. Fill them at the source, or upload a "
                       "Pipeline that includes an imputer.",
                       error_type=type(exc).__name__, rows_with_missing=int(has_nan.sum()))
            return report

    sample = pd.concat([complete, nan_rows])
    pred = np.asarray(model.predict(sample))

    if len(pred) != len(sample):
        report.add("prediction_length_mismatch", "error", "The model returned the wrong number of predictions.")
    elif info.task_type == "regression" and not np.all(np.isfinite(pred.astype(float))):
        report.add("non_finite_predictions", "warning", "The model produced NaN/infinite predictions for some rows.")

    if info.supports_predict_proba:
        try:
            model.predict_proba(sample.head(5))
        except Exception as exc:  # noqa: BLE001
            report.add("predict_proba_failed", "warning",
                       f"Probability prediction failed ({type(exc).__name__}); confidence analysis will be skipped.")
    return report


# =====================================================================================
# Orchestration
# =====================================================================================
@dataclass
class InputValidationResult:
    reports: dict[str, ValidationReport] = field(default_factory=dict)
    features: list[str] | None = None
    feature_types: dict[str, str] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return all(r.is_valid for r in self.reports.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_count": sum(len(r.errors) for r in self.reports.values()),
            "warning_count": sum(len(r.warnings) for r in self.reports.values()),
            "features": self.features,
            "feature_types": self.feature_types,
            "sections": {k: r.to_dict() for k, r in self.reports.items()},
        }


def validate_analysis_inputs(model: Any, info: ModelInfo, reference_df: pd.DataFrame, new_df: pd.DataFrame,
                             target: str | None = None,
                             config: ValidationConfig = DEFAULT_CONFIG) -> InputValidationResult:
    """Run every check needed before an analysis. Stops early only where later checks are meaningless."""
    result = InputValidationResult()
    result.reports["reference"] = validate_dataset(reference_df, "reference", config)
    result.reports["new"] = validate_dataset(new_df, "new", config)
    if reference_df.empty or new_df.empty:     # no rows/columns: nothing further can be checked
        return result

    features, compat = validate_compatibility(info, reference_df, new_df, target)
    result.reports["compatibility"] = compat
    result.features = features
    result.feature_types = compat.facts.get("feature_types", {})

    result.reports["reference_target"] = validate_target(reference_df, target, info, "reference", False, config)
    result.reports["new_target"] = validate_target(new_df, target, info, "new", True, config)

    if compat.is_valid and features:
        for role, df in (("reference", reference_df), ("new", new_df)):
            result.reports[f"{role}_prediction"] = smoke_test_prediction(model, info, df, features, role, config)
    return result
