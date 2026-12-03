"""Phase 3: model loading and inspection."""
import json

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC

from app.ml.model_loader import inspect_model, load_and_inspect, load_model_file
from app.ml.validation_report import ValidationFailed


def test_classifier_pipeline_inspection(clf_pipeline, save_model):
    model, info, report = load_and_inspect(save_model(clf_pipeline))
    assert report.is_valid
    assert info.task_type == "classification"
    assert info.is_pipeline and info.has_builtin_preprocessing
    assert info.final_estimator == "LogisticRegression"
    assert info.feature_names[:2] == ["age", "annual_income"]
    assert info.n_features == 7
    assert info.classes == [0, 1]
    assert info.supports_predict_proba
    assert "trusted_model_only" in report.codes()
    json.dumps(info.to_dict())                       # metadata must be JSON-serialisable


def test_regressor_inspection(reg_pipeline, save_model):
    _, info, report = load_and_inspect(save_model(reg_pipeline))
    assert report.is_valid
    assert info.task_type == "regression"
    assert info.classes is None and not info.supports_predict_proba


def test_bare_estimator_without_names_warns():
    X, y = np.random.default_rng(0).normal(size=(50, 3)), np.arange(50) % 2
    info, report = inspect_model(LogisticRegression().fit(X, y))
    assert info.feature_names is None and info.n_features == 3
    assert {"no_feature_names", "no_builtin_preprocessing"} <= report.codes()
    assert report.is_valid                            # warnings only


def test_classifier_without_probabilities():
    X, y = np.random.default_rng(0).normal(size=(40, 2)), np.arange(40) % 2
    info, report = inspect_model(SVC().fit(X, y))
    assert not info.supports_predict_proba
    assert "no_predict_proba" in report.codes()


def test_unfitted_model_rejected():
    info, report = inspect_model(LinearRegression())
    assert info is None and "model_not_fitted" in report.codes()


def test_non_model_object_rejected():
    info, report = inspect_model({"weights": [1, 2]})
    assert info is None and "not_a_model" in report.codes()


def test_unsupported_estimator_type_rejected():
    km = KMeans(n_clusters=2, n_init=1, random_state=0).fit(np.random.default_rng(0).normal(size=(20, 2)))
    info, report = inspect_model(km)
    assert info is None and "unsupported_model_type" in report.codes()


def test_corrupt_file_rejected(tmp_path):
    p = tmp_path / "bad.joblib"
    p.write_bytes(np.random.default_rng(1).bytes(1000))
    with pytest.raises(ValidationFailed) as e:
        load_model_file(p)
    assert e.value.code == "corrupt_model_file"


def test_truncated_file_rejected(clf_pipeline, save_model):
    path = save_model(clf_pipeline)
    path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(ValidationFailed) as e:
        load_model_file(path)
    assert e.value.code in {"corrupt_model_file", "incompatible_model_file"}


def test_empty_and_missing_files(tmp_path):
    (tmp_path / "e.joblib").write_bytes(b"")
    with pytest.raises(ValidationFailed, match="empty"):
        load_model_file(tmp_path / "e.joblib")
    with pytest.raises(ValidationFailed) as e:
        load_model_file(tmp_path / "missing.joblib")
    assert e.value.code == "model_not_found"


def test_error_messages_do_not_leak_paths(tmp_path):
    p = tmp_path / "secret_dir_name.joblib"
    p.write_bytes(b"not a pickle at all")
    with pytest.raises(ValidationFailed) as e:
        load_model_file(p)
    assert "secret_dir_name" not in e.value.message and str(tmp_path) not in e.value.message


def test_version_mismatch_is_reported(clf_pipeline, save_model, monkeypatch):
    import sklearn.base
    # scikit-learn writes its own version into the file when saving; pretend it is older
    monkeypatch.setattr(sklearn.base, "__version__", "1.0.2")
    path = save_model(clf_pipeline)
    monkeypatch.undo()
    _, info, report = load_and_inspect(path)
    issue = next(i for i in report.issues if i.code == "sklearn_version_mismatch")
    assert issue.details["trained_version"] == "1.0.2"
    assert report.is_valid                            # warning, not error
