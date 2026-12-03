"""Dataset upload, validation and loading. CSV content stays on disk; the database keeps a profile."""
from __future__ import annotations

from typing import BinaryIO

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.database.models import Dataset, MLModel
from app.ml.data_validation import read_csv_file, validate_dataset
from app.ml.preprocessing import feature_kinds
from app.ml.validation_report import ValidationFailed
from app.utils.file_utils import ALLOWED_DATASET_EXTENSIONS, delete_stored_file, safe_join, save_upload

KINDS = ("reference", "new")


def upload_dataset(db: Session, settings: Settings, stream: BinaryIO, filename: str, kind: str,
                   name: str | None = None, model_id: str | None = None) -> Dataset:
    if kind not in KINDS:
        raise ValueError(kind)
    if model_id and db.get(MLModel, model_id) is None:
        raise NotFoundError("Model", model_id)
    stored = save_upload(stream, filename, settings.datasets_dir, ALLOWED_DATASET_EXTENSIONS,
                         settings.max_dataset_size_mb)
    try:
        df, read_report = read_csv_file(stored.path)
    except ValidationFailed:
        delete_stored_file(settings.datasets_dir, stored.stored_name)
        raise
    report = validate_dataset(df, kind)
    report.issues = read_report.issues + report.issues
    ds = Dataset(
        kind=kind, name=(name or stored.original_name)[:200], stored_name=stored.stored_name,
        original_filename=stored.original_name, size_bytes=stored.size_bytes, sha256=stored.sha256,
        n_rows=int(df.shape[0]), n_columns=int(df.shape[1]), columns=[str(c) for c in df.columns],
        column_types=feature_kinds(df, list(df.columns)), validation_status=report.status,
        validation=report.to_dict(), model_id=model_id if kind == "reference" else None)
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


def get_dataset(db: Session, dataset_id: str) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise NotFoundError("Dataset", dataset_id)
    return ds


def list_datasets(db: Session, kind: str | None = None, model_id: str | None = None) -> list[Dataset]:
    q = select(Dataset).order_by(Dataset.created_at.desc())
    if kind:
        q = q.where(Dataset.kind == kind)
    if model_id:
        q = q.where(Dataset.model_id == model_id)
    return list(db.scalars(q))


def load_dataframe(settings: Settings, ds: Dataset) -> pd.DataFrame:
    df, _ = read_csv_file(safe_join(settings.datasets_dir, ds.stored_name))
    return df
