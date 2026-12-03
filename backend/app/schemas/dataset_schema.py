"""Dataset API shapes."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    id: str
    kind: str
    name: str
    original_filename: str
    size_bytes: int
    n_rows: int
    n_columns: int
    columns: list[str]
    column_types: dict[str, str]
    validation_status: str
    model_id: str | None
    created_at: datetime


class DatasetDetail(DatasetOut):
    validation: dict[str, Any]
