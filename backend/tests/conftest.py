"""Shared test fixtures: small trained models and datasets built from the synthetic generator."""
import io
import os
import tempfile

# Point all storage at a throw-away folder BEFORE the app is imported, so tests never
# touch the real storage/ or reports/ folders.
_TMP = tempfile.mkdtemp(prefix="driftguard_test_")
os.environ["DRIFTGUARD_STORAGE_DIR"] = os.path.join(_TMP, "storage")
os.environ["DRIFTGUARD_REPORTS_DIR"] = os.path.join(_TMP, "reports")

import joblib  # noqa: E402
import pytest  # noqa: E402
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.synthetic_data import TASKS, generate_dataset


def _pipeline(task, estimator):
    spec = TASKS[task]
    prep = ColumnTransformer([("num", StandardScaler(), spec.numeric_features),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), spec.categorical_features)])
    df = generate_dataset(task, 600, 1)
    return Pipeline([("preprocess", prep), ("model", estimator)]).fit(df[spec.features], df[spec.target])


@pytest.fixture(scope="session")
def clf_pipeline():
    return _pipeline("classification", LogisticRegression(max_iter=1000))


@pytest.fixture(scope="session")
def reg_pipeline():
    return _pipeline("regression", RandomForestRegressor(n_estimators=20, random_state=0))


@pytest.fixture(scope="session")
def clf_reference():
    return generate_dataset("classification", 300, 2)


@pytest.fixture(scope="session")
def clf_new():
    return generate_dataset("classification", 300, 3)


@pytest.fixture(scope="session")
def reg_reference():
    return generate_dataset("regression", 300, 2)


@pytest.fixture
def save_model(tmp_path):
    def _save(obj, name="model.joblib"):
        path = tmp_path / name
        joblib.dump(obj, path)
        return path
    return _save


# ------------------------------------------------------------------ API fixtures
@pytest.fixture
def client(tmp_path):
    """A TestClient with its own empty storage folder and database."""
    from fastapi.testclient import TestClient

    from app.core.config import Settings, get_settings
    from app.main import app

    test_settings = Settings(storage_dir=tmp_path / "storage", reports_dir=tmp_path / "reports")
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as c:
        c.settings = test_settings
        yield c
    app.dependency_overrides.clear()


def joblib_bytes(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()


def csv_bytes(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture(scope="session")
def clf_model_bytes(clf_pipeline):
    return joblib_bytes(clf_pipeline)


@pytest.fixture(scope="session")
def reg_model_bytes(reg_pipeline):
    return joblib_bytes(reg_pipeline)
