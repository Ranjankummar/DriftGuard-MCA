"""Phase 3: CSV, compatibility, target and prediction validation."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.ml.data_validation import (
    ValidationConfig, read_csv_file, smoke_test_prediction, validate_analysis_inputs,
    validate_compatibility, validate_dataset, validate_target,
)
from app.ml.model_loader import inspect_model
from app.ml.preprocessing import feature_kind, prepare_features, resolve_features
from app.ml.validation_report import ValidationFailed


@pytest.fixture(scope="module")
def clf_info(clf_pipeline):
    return inspect_model(clf_pipeline)[0]


@pytest.fixture(scope="module")
def reg_info(reg_pipeline):
    return inspect_model(reg_pipeline)[0]


# ---------------------------------------------------------------- reading
def test_read_valid_csv(tmp_path, clf_new):
    p = tmp_path / "ok.csv"
    clf_new.to_csv(p, index=False)
    df, report = read_csv_file(p)
    assert df.shape == clf_new.shape and report.is_valid


@pytest.mark.parametrize("content,code", [
    (b"", "empty_file"),
    (b"a,b,a\n1,2,3\n", "duplicate_columns"),
    (b"a,b\n1,2\n3\n4,5,6,7\n", "invalid_csv"),
    (b"\xff\xfe\x00b\x00a\xd8", "invalid_encoding"),
    (b",,\n1,2,3\n", "no_header"),
])
def test_unreadable_csvs_rejected(tmp_path, content, code):
    p = tmp_path / "bad.csv"
    p.write_bytes(content)
    with pytest.raises(ValidationFailed) as e:
        read_csv_file(p)
    assert e.value.code == code


def test_bom_is_handled(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_bytes("﻿age,region\n30,north\n".encode("utf-8"))
    df, _ = read_csv_file(p)
    assert list(df.columns) == ["age", "region"]


def test_unnamed_index_column_warned(tmp_path, clf_new):
    p = tmp_path / "idx.csv"
    clf_new.to_csv(p)                                   # index saved -> 'Unnamed: 0'
    _, report = read_csv_file(p)
    assert "unnamed_column" in report.codes()


def test_na_strings_become_missing(tmp_path):
    """Document pandas behaviour: 'N/A', 'NA', 'null' and blanks are read as missing values."""
    p = tmp_path / "na.csv"
    p.write_text("x\n1\nN/A\nNA\nnull\n\n5\n")
    df, _ = read_csv_file(p)
    assert df["x"].isna().sum() == 3 and is_float(df["x"])


def is_float(s):
    return s.dtype.kind == "f"


# ---------------------------------------------------------------- single dataset
def test_clean_dataset_is_valid(clf_new):
    r = validate_dataset(clf_new, "new")
    assert r.status == "valid"
    assert r.facts["rows"] == 300 and "region" in r.facts["categorical_columns"]


def test_header_only_dataset(clf_new):
    assert "no_rows" in validate_dataset(clf_new.head(0), "new").codes()


def test_small_dataset_warning(clf_new):
    r = validate_dataset(clf_new.head(10), "new")
    assert r.is_valid and "small_dataset" in r.codes()


def test_infinite_values_are_errors(clf_new):
    df = clf_new.copy()
    df.loc[0, "annual_income"] = np.inf
    df.loc[1, "annual_income"] = -np.inf
    r = validate_dataset(df, "new")
    issue = next(i for i in r.issues if i.code == "infinite_values")
    assert issue.severity == "error" and issue.details["count"] == 2 and issue.column == "annual_income"


def test_missing_value_severity_depends_on_ratio(clf_new):
    df = clf_new.copy().astype({"age": float})
    df.loc[:4, "age"] = np.nan                         # 5/300 -> info
    assert next(i for i in validate_dataset(df, "n").issues if i.code == "missing_values").severity == "info"
    df.loc[:149, "age"] = np.nan                       # 50 % -> warning
    assert next(i for i in validate_dataset(df, "n").issues if i.code == "missing_values").severity == "warning"


def test_empty_column_and_constant_column(clf_new):
    df = clf_new.assign(blank=np.nan, same=7)
    codes = validate_dataset(df, "new").codes()
    assert {"empty_column", "constant_column"} <= codes


def test_mixed_type_column(clf_new):
    df = clf_new.copy().astype({"credit_score": object})
    df.loc[3, "credit_score"] = "unknown"
    assert "mixed_type_column" in validate_dataset(df, "new").codes()


def test_row_limit(clf_new):
    r = validate_dataset(clf_new, "new", ValidationConfig(max_rows=100))
    assert "too_many_rows" in r.codes() and not r.is_valid


def test_duplicate_rows_info(clf_new):
    df = pd.concat([clf_new, clf_new.head(3)])
    assert "duplicate_rows" in validate_dataset(df, "new").codes()


# ---------------------------------------------------------------- compatibility
def test_compatible_inputs(clf_info, clf_reference, clf_new):
    features, r = validate_compatibility(clf_info, clf_reference, clf_new, "default")
    assert r.status == "valid"
    assert features == clf_info.feature_names
    assert r.facts["feature_types"]["region"] == "categorical"
    assert r.facts["feature_types"]["age"] == "numeric"


def test_missing_feature_column(clf_info, clf_reference, clf_new):
    _, r = validate_compatibility(clf_info, clf_reference, clf_new.drop(columns=["credit_score"]), "default")
    issue = next(i for i in r.issues if i.code == "missing_columns")
    assert issue.severity == "error" and issue.details["columns"] == ["credit_score"]


def test_unexpected_column_is_only_a_warning(clf_info, clf_reference, clf_new):
    _, r = validate_compatibility(clf_info, clf_reference, clf_new.assign(customer_id=1), "default")
    assert r.is_valid and "unexpected_columns" in r.codes()


def test_text_in_numeric_feature(clf_info, clf_reference, clf_new):
    df = clf_new.copy().astype({"credit_score": object})
    df.loc[0, "credit_score"] = "unknown"
    _, r = validate_compatibility(clf_info, clf_reference, df, "default")
    issue = next(i for i in r.issues if i.code == "dtype_mismatch")
    assert issue.severity == "error" and "unknown" in issue.message


def test_unseen_categories(clf_info, clf_reference, clf_new):
    df = clf_new.copy()
    df.loc[:29, "region"] = "central"
    _, r = validate_compatibility(clf_info, clf_reference, df, "default")
    issue = next(i for i in r.issues if i.code == "unseen_categories")
    assert issue.details["unseen_values"] == ["central"] and issue.details["affected_ratio"] == 0.1


def test_target_cannot_be_a_feature(clf_info, clf_reference, clf_new):
    _, r = validate_compatibility(clf_info, clf_reference, clf_new, "credit_score")
    assert "target_is_feature" in r.codes() and not r.is_valid


def test_bare_model_fallback_to_reference_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
    info, _ = inspect_model(LogisticRegression().fit(X.to_numpy(), np.arange(60) % 2))
    ref = X.assign(y=np.arange(60) % 2)
    assert resolve_features(info, ref, "y") == ["a", "b", "c"]
    _, r = validate_compatibility(info, ref.drop(columns=["c"]), ref, "y")
    assert "feature_count_mismatch" in r.codes()


def test_bare_model_with_text_features_rejected(clf_reference):
    num = clf_reference[["age", "credit_score"]]
    info, _ = inspect_model(LogisticRegression().fit(num, clf_reference["default"]))
    ref = clf_reference[["age", "credit_score", "default"]].assign(age=clf_reference["region"])
    _, r = validate_compatibility(info, ref, ref, "default")
    assert "non_numeric_for_bare_model" in r.codes()


# ---------------------------------------------------------------- target
def test_no_target_selected(clf_info, clf_new):
    r = validate_target(clf_new, None, clf_info, "new", required=True)
    assert r.is_valid and r.facts["labels_available"] is False


def test_target_missing_required_vs_optional(clf_info, clf_new):
    df = clf_new.drop(columns=["default"])
    assert not validate_target(df, "default", clf_info, "new", required=True).is_valid
    assert validate_target(df, "default", clf_info, "reference", required=False).is_valid


def test_partially_missing_labels(clf_info, clf_new):
    df = clf_new.copy().astype({"default": float})
    df.loc[:9, "default"] = np.nan
    r = validate_target(df, "default", clf_info, "new", required=True)
    assert r.is_valid and "target_missing_values" in r.codes() and r.facts["labelled_rows"] == 290


def test_all_labels_missing(clf_info, clf_new):
    r = validate_target(clf_new.assign(default=np.nan), "default", clf_info, "new", required=True)
    assert "target_all_missing" in r.codes()


def test_label_mismatch_and_unknown_labels(clf_info, clf_new):
    r = validate_target(clf_new.assign(default=np.where(clf_new.default == 1, "yes", "no")),
                        "default", clf_info, "new", True)
    assert "label_mismatch" in r.codes()
    r2 = validate_target(clf_new.assign(default=clf_new.default.replace({1: 2})), "default", clf_info, "new", True)
    assert r2.is_valid is False or "unknown_labels" in r2.codes()


def test_string_vs_int_label_hint(clf_info, clf_new):
    r = validate_target(clf_new.assign(default=clf_new.default.astype(str)), "default", clf_info, "new", True)
    issue = next(i for i in r.issues if i.code == "label_mismatch")
    assert "data type" in issue.message


def test_single_class_labels(clf_info, clf_new):
    r = validate_target(clf_new.assign(default=0), "default", clf_info, "new", True)
    assert r.is_valid and "single_class_labels" in r.codes()


def test_continuous_target_for_classifier(clf_info, clf_new):
    r = validate_target(clf_new.assign(default=np.linspace(0, 1, len(clf_new))), "default", clf_info, "new", True)
    assert "target_looks_continuous" in r.codes()


def test_regression_target_checks(reg_info, reg_reference):
    assert validate_target(reg_reference, "energy_kwh", reg_info, "new", True).is_valid
    bad = reg_reference.assign(energy_kwh="high")
    assert "target_not_numeric" in validate_target(bad, "energy_kwh", reg_info, "new", True).codes()


# ---------------------------------------------------------------- smoke test & preprocessing
def test_smoke_test_passes(clf_pipeline, clf_info, clf_new):
    r = smoke_test_prediction(clf_pipeline, clf_info, clf_new, clf_info.feature_names, "new")
    assert r.is_valid and r.facts["rows_tested"] == 50


def test_smoke_test_detects_missing_value_failure(clf_pipeline, clf_info, clf_new):
    df = clf_new.copy().astype({"age": float})
    df.loc[100:109, "age"] = np.nan                     # beyond the first 50 rows on purpose
    r = smoke_test_prediction(clf_pipeline, clf_info, df, clf_info.feature_names, "new")
    issue = next(i for i in r.issues if i.code == "prediction_failed_missing_values")
    assert issue.details["rows_with_missing"] == 10


def test_nan_tolerant_model_passes(reg_pipeline, reg_info, reg_reference):
    df = reg_reference.copy()
    df.loc[:9, "temperature_c"] = np.nan
    r = smoke_test_prediction(reg_pipeline, reg_info, df, reg_info.feature_names, "new")
    assert r.is_valid


def test_prepare_features_keeps_values_and_order(clf_new):
    cols = ["region", "age"]
    X = prepare_features(clf_new.assign(extra=1), cols)
    assert list(X.columns) == cols
    pd.testing.assert_series_equal(X["age"], clf_new["age"])


def test_feature_kind():
    assert feature_kind(pd.Series([1, 2, 3])) == "numeric"
    assert feature_kind(pd.Series([1.5, np.nan])) == "numeric"
    assert feature_kind(pd.Series(["a", "b"])) == "categorical"
    assert feature_kind(pd.Series([True, False])) == "categorical"


# ---------------------------------------------------------------- orchestration
def test_full_validation_valid(clf_pipeline, clf_info, clf_reference, clf_new):
    res = validate_analysis_inputs(clf_pipeline, clf_info, clf_reference, clf_new, "default")
    assert res.is_valid
    assert set(res.reports) == {"reference", "new", "compatibility", "reference_target", "new_target",
                                "reference_prediction", "new_prediction"}
    out = res.to_dict()
    assert out["error_count"] == 0 and out["features"] == clf_info.feature_names


def test_full_validation_without_labels(clf_pipeline, clf_info, clf_reference, clf_new):
    res = validate_analysis_inputs(clf_pipeline, clf_info, clf_reference, clf_new.drop(columns=["default"]))
    assert res.is_valid
    assert res.reports["new_target"].facts["labels_available"] is False


def test_full_validation_skips_prediction_when_incompatible(clf_pipeline, clf_info, clf_reference, clf_new):
    res = validate_analysis_inputs(clf_pipeline, clf_info, clf_reference, clf_new.drop(columns=["age"]), "default")
    assert not res.is_valid and "new_prediction" not in res.reports


def test_full_validation_empty_dataset(clf_pipeline, clf_info, clf_reference, clf_new):
    res = validate_analysis_inputs(clf_pipeline, clf_info, clf_reference, clf_new.head(0), "default")
    assert not res.is_valid and "compatibility" not in res.reports
