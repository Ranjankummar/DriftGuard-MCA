"""Phase 3: safe file handling (names, types, sizes, path traversal)."""
import io

import pytest

from app.ml.validation_report import ValidationFailed
from app.utils.file_utils import (
    ALLOWED_DATASET_EXTENSIONS, ALLOWED_MODEL_EXTENSIONS, delete_stored_file, safe_join,
    sanitize_filename, save_upload, validate_extension, validate_size,
)


@pytest.mark.parametrize("raw,expected", [
    ("model.joblib", "model.joblib"),
    ("my model (v2).joblib", "my_model_v2.joblib"),
    ("../../etc/passwd", "passwd"),
    ("C:\\Windows\\..\\evil.csv", "evil.csv"),
    ("CON.csv", "_CON.csv"),
    ("", "file"),
    ("...", "file"),
    ("données_été.csv", "donnees_ete.csv"),
])
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_sanitize_limits_length():
    assert len(sanitize_filename("a" * 500 + ".csv")) <= 120


@pytest.mark.parametrize("name", ["data.csv", "DATA.CSV"])
def test_allowed_dataset_extension(name):
    assert validate_extension(name, ALLOWED_DATASET_EXTENSIONS) == ".csv"


@pytest.mark.parametrize("name", ["model.pkl", "data.csv.exe", "noext", "model.joblib.csv"])
def test_rejected_model_extension(name):
    with pytest.raises(ValidationFailed) as e:
        validate_extension(name, ALLOWED_MODEL_EXTENSIONS)
    assert e.value.code == "invalid_extension"


def test_size_limits():
    validate_size(1024, max_mb=1)
    with pytest.raises(ValidationFailed, match="empty"):
        validate_size(0, max_mb=1)
    with pytest.raises(ValidationFailed) as e:
        validate_size(2 * 1024 * 1024, max_mb=1)
    assert e.value.code == "file_too_large"


def test_safe_join_blocks_traversal(tmp_path):
    assert safe_join(tmp_path, "ok.csv") == (tmp_path / "ok.csv").resolve()
    for bad in ["../outside.csv", "../../x", "/etc/passwd"]:
        with pytest.raises(ValidationFailed) as e:
            safe_join(tmp_path, bad)
        assert e.value.code == "unsafe_path"


def test_save_upload_stores_under_random_name(tmp_path):
    stored = save_upload(io.BytesIO(b"a,b\n1,2\n"), "../../my data.csv", tmp_path,
                         ALLOWED_DATASET_EXTENSIONS, max_mb=1)
    assert stored.path.parent == tmp_path.resolve()
    assert stored.stored_name.endswith(".csv") and len(stored.stored_name) == 36
    assert stored.original_name == "my_data.csv"
    assert stored.size_bytes == 8 and len(stored.sha256) == 64
    assert stored.path.read_bytes() == b"a,b\n1,2\n"


def test_two_uploads_never_collide(tmp_path):
    a = save_upload(io.BytesIO(b"x"), "same.csv", tmp_path, ALLOWED_DATASET_EXTENSIONS, 1)
    b = save_upload(io.BytesIO(b"y"), "same.csv", tmp_path, ALLOWED_DATASET_EXTENSIONS, 1)
    assert a.stored_name != b.stored_name


def test_oversized_upload_is_stopped_and_cleaned_up(tmp_path):
    big = io.BytesIO(b"0" * (3 * 1024 * 1024))
    with pytest.raises(ValidationFailed) as e:
        save_upload(big, "big.csv", tmp_path, ALLOWED_DATASET_EXTENSIONS, max_mb=1)
    assert e.value.code == "file_too_large"
    assert list(tmp_path.iterdir()) == []          # partial file removed


def test_empty_upload_rejected_and_cleaned_up(tmp_path):
    with pytest.raises(ValidationFailed):
        save_upload(io.BytesIO(b""), "e.csv", tmp_path, ALLOWED_DATASET_EXTENSIONS, 1)
    assert list(tmp_path.iterdir()) == []


def test_wrong_type_rejected_before_writing(tmp_path):
    with pytest.raises(ValidationFailed):
        save_upload(io.BytesIO(b"x"), "model.pkl", tmp_path, ALLOWED_MODEL_EXTENSIONS, 1)
    assert list(tmp_path.iterdir()) == []


def test_delete_stored_file(tmp_path):
    s = save_upload(io.BytesIO(b"x"), "a.csv", tmp_path, ALLOWED_DATASET_EXTENSIONS, 1)
    delete_stored_file(tmp_path, s.stored_name)
    assert not s.path.exists()
    with pytest.raises(ValidationFailed):
        delete_stored_file(tmp_path, "../../important.txt")
