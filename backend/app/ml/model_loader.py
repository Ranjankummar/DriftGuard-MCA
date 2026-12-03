"""
Loading and inspecting uploaded models.

SECURITY WARNING — TRUSTED MODELS ONLY
    A .joblib file is a Python "pickle". Loading a pickle can run arbitrary code
    hidden in the file. No check done *after* loading can undo that, and no simple
    check *before* loading can make it safe. DriftGuard therefore treats uploaded
    models as TRUSTED-ONLY: upload only files you or your team created.
    (A safer future option is a restricted format such as `skops`, which only loads
    an allow-listed set of types.)

What this module does once a trusted file is loaded:
    * catches every way loading can fail and explains it in plain language
    * detects scikit-learn version mismatches (a common cause of wrong predictions)
    * confirms the object is a fitted scikit-learn classifier or regressor
    * extracts the facts later phases need: expected feature names/order,
      classes, whether probabilities are available, whether preprocessing is built in
"""
from __future__ import annotations

import pickle
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.base import is_classifier, is_regressor
from sklearn.exceptions import InconsistentVersionWarning, NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app.ml.validation_report import ValidationFailed, ValidationReport

TRUSTED_MODEL_NOTICE = (
    "Model files (.joblib/pickle) can execute code when loaded. "
    "Only upload models from a trusted source."
)


@dataclass
class ModelInfo:
    task_type: str                         # "classification" | "regression"
    model_class: str                       # class of the whole object, e.g. "Pipeline"
    final_estimator: str                   # e.g. "RandomForestRegressor"
    is_pipeline: bool
    pipeline_steps: list[str]
    has_builtin_preprocessing: bool        # pipeline contains transformer steps
    feature_names: list[str] | None        # exact names + order, if the model knows them
    n_features: int | None
    classes: list[Any] | None
    supports_predict_proba: bool
    sklearn_version_trained: str | None    # from the file, if recorded
    sklearn_version_runtime: str = sklearn.__version__
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_plain(v: Any) -> Any:
    """numpy scalars -> python scalars (JSON-safe)."""
    return v.item() if hasattr(v, "item") else v


def load_model_file(path: Path) -> tuple[Any, list[str]]:
    """
    Load a joblib file. Returns (object, captured_warning_messages).
    Raises ValidationFailed with a user-friendly message on failure.
    """
    path = Path(path)
    if not path.is_file():
        raise ValidationFailed("model_not_found", "Model file not found.")
    if path.stat().st_size == 0:
        raise ValidationFailed("empty_file", "The model file is empty.")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            obj = joblib.load(path)
        except ModuleNotFoundError as exc:
            raise ValidationFailed(
                "missing_dependency",
                f"The model needs a Python package that is not installed ('{exc.name}'). "
                "Only scikit-learn models are supported.") from exc
        except (pickle.UnpicklingError, EOFError, zlib.error, ValueError, KeyError, IndexError) as exc:
            raise ValidationFailed(
                "corrupt_model_file",
                "The file could not be read as a joblib model. It may be corrupted, "
                "truncated, or not a joblib file.") from exc
        except (AttributeError, ImportError, TypeError) as exc:
            raise ValidationFailed(
                "incompatible_model_file",
                "The model could not be reconstructed. It was probably saved with an "
                f"incompatible library version (server has scikit-learn {sklearn.__version__}).") from exc
        except Exception as exc:                     # anything else: don't leak internals
            raise ValidationFailed("model_load_error", "The model file could not be loaded.") from exc

    messages = []
    for w in caught:
        if issubclass(w.category, InconsistentVersionWarning):
            messages.append(f"version::{getattr(w.message, 'original_sklearn_version', '?')}")
        else:
            messages.append(f"other::{w.category.__name__}")
    return obj, messages


def inspect_model(model: Any) -> tuple[ModelInfo | None, ValidationReport]:
    """Check the loaded object is a usable, fitted scikit-learn model and describe it."""
    report = ValidationReport("model")
    report.add("trusted_model_only", "info", TRUSTED_MODEL_NOTICE)

    if not hasattr(model, "predict"):
        report.add("not_a_model", "error",
                   f"The file contains a '{type(model).__name__}', not a model with a predict() method.")
        return None, report

    if is_classifier(model):
        task_type = "classification"
    elif is_regressor(model):
        task_type = "regression"
    else:
        report.add("unsupported_model_type", "error",
                   f"'{type(model).__name__}' is neither a scikit-learn classifier nor regressor. "
                   "Only supervised classification and regression models are supported.")
        return None, report

    try:
        check_is_fitted(model)
    except NotFittedError:
        report.add("model_not_fitted", "error",
                   "The model has not been trained (fitted). Upload a trained model.")
        return None, report
    except TypeError:
        report.add("not_sklearn_estimator", "error",
                   "The object is not a scikit-learn estimator.")
        return None, report

    is_pipe = isinstance(model, Pipeline)
    steps = [name for name, _ in model.steps] if is_pipe else []
    final = model.steps[-1][1] if is_pipe else model
    has_prep = is_pipe and len(model.steps) > 1

    names = getattr(model, "feature_names_in_", None)
    feature_names = [str(n) for n in names] if names is not None else None
    n_features = getattr(model, "n_features_in_", None)
    classes = getattr(model, "classes_", None)

    info = ModelInfo(
        task_type=task_type,
        model_class=type(model).__name__,
        final_estimator=type(final).__name__,
        is_pipeline=is_pipe,
        pipeline_steps=steps,
        has_builtin_preprocessing=has_prep,
        feature_names=feature_names,
        n_features=int(n_features) if n_features is not None else (len(feature_names) if feature_names else None),
        classes=[_to_plain(c) for c in classes] if classes is not None else None,
        supports_predict_proba=task_type == "classification" and hasattr(model, "predict_proba"),
        sklearn_version_trained=getattr(model, "_sklearn_version", None),
        params={k: _to_plain(v) for k, v in final.get_params(deep=False).items()
                if isinstance(_to_plain(v), (int, float, str, bool, type(None)))},
    )

    # ---- warnings and facts that matter for later phases ----
    if feature_names is None:
        report.add("no_feature_names", "warning",
                   f"The model was trained without column names (expects {info.n_features} features). "
                   "DriftGuard will assume the dataset columns are in the same order as during training.")
    if not has_prep:
        report.add("no_builtin_preprocessing", "warning",
                   "The model has no built-in preprocessing. Uploaded data must already be in the exact "
                   "numeric form used for training; DriftGuard will not transform it.")
    if task_type == "classification" and not info.supports_predict_proba:
        report.add("no_predict_proba", "info",
                   "The model does not provide probabilities; confidence analysis and ROC-AUC will be skipped.")
    if task_type == "classification" and classes is not None and len(classes) < 2:
        report.add("single_class_model", "error", "The classifier was trained on only one class.")

    report.facts = {"task_type": task_type, "estimator": info.final_estimator,
                    "n_features": info.n_features, "pipeline": is_pipe}
    return info, report


def load_and_inspect(path: Path) -> tuple[Any, ModelInfo | None, ValidationReport]:
    """Full model validation: load the file, then inspect the object."""
    model, messages = load_model_file(path)
    info, report = inspect_model(model)
    for m in messages:
        kind, _, value = m.partition("::")
        if kind == "version":
            report.add("sklearn_version_mismatch", "warning",
                       f"The model was saved with scikit-learn {value}, but the server runs "
                       f"{sklearn.__version__}. Predictions may differ or fail; retrain or re-save the "
                       "model with the server's version if possible.",
                       trained_version=value, runtime_version=sklearn.__version__)
    return model, info, report
