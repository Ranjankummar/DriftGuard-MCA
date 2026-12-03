"""Dataset endpoints: upload reference / new CSV files, list, detail."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.database import get_db
from app.schemas.dataset_schema import DatasetDetail, DatasetOut
from app.services import dataset_service as svc

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


@router.post("/reference", response_model=DatasetDetail, status_code=status.HTTP_201_CREATED,
             summary="Upload a reference dataset (.csv)",
             description="Data representing what the model was built on. Optionally link it to a model.")
def upload_reference(file: UploadFile = File(...), name: str | None = Form(None), model_id: str | None = Form(None),
                     db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    return svc.upload_dataset(db, settings, file.file, file.filename or "reference.csv", "reference", name,
                              model_id or None)


@router.post("/new", response_model=DatasetDetail, status_code=status.HTTP_201_CREATED,
             summary="Upload a new dataset (.csv) to analyse",
             description="May include the actual label column; you choose it as the target when running an analysis.")
def upload_new(file: UploadFile = File(...), name: str | None = Form(None),
               db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    return svc.upload_dataset(db, settings, file.file, file.filename or "new.csv", "new", name)


@router.get("", response_model=list[DatasetOut], summary="List datasets")
def list_datasets(kind: Literal["reference", "new"] | None = Query(None), model_id: str | None = Query(None),
                  db: Session = Depends(get_db)):
    return svc.list_datasets(db, kind, model_id)


@router.get("/{dataset_id}", response_model=DatasetDetail, summary="Dataset metadata and validation report")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    return svc.get_dataset(db, dataset_id)
