"""Retraining endpoints: train a candidate from an analysis; view comparisons."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.database import get_db
from app.database.models import RetrainingRecord
from app.schemas.analysis_schema import RetrainingOut, RetrainRequest
from app.services import retraining_service as svc

router = APIRouter(tags=["Retraining"])


def to_out(settings: Settings, r: RetrainingRecord, with_result: bool = True) -> RetrainingOut:
    out = RetrainingOut.model_validate(r)
    if with_result:
        out.result = svc.load_retraining_result(settings, r)
    return out


@router.post("/api/analyses/{analysis_id}/retrain", response_model=RetrainingOut, status_code=status.HTTP_201_CREATED,
             summary="Train a candidate model and compare it with the active model",
             description="Requires a completed analysis with actual labels. The candidate is saved as a CANDIDATE "
                         "version; the active model is NOT replaced (use the approve endpoint).")
def retrain(analysis_id: str, body: RetrainRequest | None = None, db: Session = Depends(get_db),
            settings: Settings = Depends(get_settings)):
    record = svc.retrain_from_analysis(db, settings, analysis_id, (body or RetrainRequest()).options())
    return to_out(settings, record)


@router.get("/api/models/{model_id}/comparison", response_model=list[RetrainingOut],
            summary="Candidate vs existing comparisons for a model (newest first)")
def comparisons(model_id: str, include_results: bool = Query(True), db: Session = Depends(get_db),
                settings: Settings = Depends(get_settings)):
    return [to_out(settings, r, include_results) for r in svc.list_retraining(db, model_id)]


@router.get("/api/retraining/{retraining_id}", response_model=RetrainingOut, summary="One retraining record")
def get_one(retraining_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    return to_out(settings, svc.get_retraining(db, retraining_id))
