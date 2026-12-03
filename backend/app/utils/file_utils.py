"""
Safe handling of uploaded files.

Rules enforced here:
1. Only allowed extensions are accepted (.joblib for models, .csv for datasets).
2. Files larger than the configured limit are rejected — checked WHILE writing, so a
   huge upload is stopped early instead of filling the disk.
3. The user's filename is never used as a path. Files are stored under a random
   UUID-based name inside a controlled directory. The original name is kept only as
   a cleaned-up label for display.
4. Every final path is resolved and checked to lie inside the storage directory
   (protection against path traversal such as "../../windows/system32/x").
5. Internal paths are never shown to users; the API refers to files by stored name/id.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.ml.validation_report import ValidationFailed

ALLOWED_MODEL_EXTENSIONS = frozenset({".joblib"})
ALLOWED_DATASET_EXTENSIONS = frozenset({".csv"})

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK = 1024 * 1024  # 1 MB


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """
    Turn any user-supplied filename into a harmless display name.
    'C:\\fake\\..\\my model (v2).joblib' -> 'my_model_v2.joblib'
    """
    name = (name or "").replace("\\", "/").split("/")[-1]           # drop any directory part
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = _UNSAFE_CHARS.sub("_", name).strip("._ ")
    name = re.sub(r"_+", "_", name)
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = stem.strip("._ ") or "file"
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    ext = ext[:10]
    stem = stem[: max_length - len(ext) - 1]
    return f"{stem}.{ext}" if ext else stem


def get_extension(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def validate_extension(filename: str, allowed: frozenset[str]) -> str:
    ext = get_extension(filename)
    if ext not in allowed:
        raise ValidationFailed(
            "invalid_extension",
            f"File type '{ext or 'none'}' is not supported. Allowed: {', '.join(sorted(allowed))}.",
        )
    return ext


def validate_size(size_bytes: int, max_mb: float) -> None:
    if size_bytes <= 0:
        raise ValidationFailed("empty_file", "The uploaded file is empty.")
    if size_bytes > max_mb * 1024 * 1024:
        raise ValidationFailed(
            "file_too_large", f"File is {size_bytes / 1048576:.1f} MB; the limit is {max_mb:g} MB.")


def safe_join(base_dir: Path, filename: str) -> Path:
    """Join and verify the result stays inside base_dir. Raises on traversal attempts."""
    base = Path(base_dir).resolve()
    target = (base / filename).resolve()
    if base != target.parent and base not in target.parents:
        raise ValidationFailed("unsafe_path", "Invalid file location.")
    return target


@dataclass
class StoredFile:
    stored_name: str        # name on disk (UUID-based) — safe to put in the database
    original_name: str      # cleaned user filename — for display only
    path: Path              # internal; never returned to API clients
    size_bytes: int
    sha256: str


def save_upload(stream: BinaryIO, original_name: str, dest_dir: Path,
                allowed_extensions: frozenset[str], max_mb: float) -> StoredFile:
    """
    Stream an upload to disk in 1 MB chunks, enforcing type and size limits.
    On any failure the partial file is deleted.
    """
    ext = validate_extension(original_name, allowed_extensions)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}{ext}"
    path = safe_join(dest_dir, stored_name)

    limit = max_mb * 1024 * 1024
    size, digest = 0, hashlib.sha256()
    try:
        with open(path, "wb") as out:
            while chunk := stream.read(_CHUNK):
                size += len(chunk)
                if size > limit:
                    raise ValidationFailed(
                        "file_too_large", f"File exceeds the {max_mb:g} MB limit.")
                digest.update(chunk)
                out.write(chunk)
        validate_size(size, max_mb)
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    return StoredFile(stored_name, sanitize_filename(original_name), path, size, digest.hexdigest())


def delete_stored_file(dest_dir: Path, stored_name: str) -> None:
    safe_join(dest_dir, stored_name).unlink(missing_ok=True)
