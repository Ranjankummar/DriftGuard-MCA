"""Dashboard summary and settings endpoints — every number comes from the database."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.analyses import to_summary
from app.database.database import get_db
from app.database.models import Analysis, MLModel, ModelVersionRow
from app.schemas.analysis_schema import DashboardSummary, SettingsOut, SettingsUpdate
from app.services import settings_service

router = APIRouter(tags=["Dashboard & settings"])


@router.get("/api/dashboard/summary", response_model=DashboardSummary, summary="Monitoring summary")
def summary(db: Session = Depends(get_db)):
    count = lambda q: int(db.scalar(select(func.count()).select_from(q.subquery())) or 0)  # noqa: E731
    completed = select(Analysis).where(Analysis.status == "completed")
    recs = dict(db.execute(select(Analysis.recommendation, func.count()).where(Analysis.status == "completed")
                           .group_by(Analysis.recommendation)).all())
    recent = db.scalars(select(Analysis).order_by(Analysis.created_at.desc()).limit(5))
    return DashboardSummary(
        total_models=count(select(MLModel)),
        total_analyses=count(select(Analysis)),
        completed_analyses=count(completed),
        drift_alerts=count(completed.where(Analysis.drift_status.in_(("Dataset Drift", "Partial Drift")))),
        retraining_recommendations=int(recs.get("Retraining Recommended", 0)),
        investigate_recommendations=int(recs.get("Investigate", 0)),
        pending_candidates=count(select(ModelVersionRow).where(ModelVersionRow.status == "candidate")),
        recommendation_counts={k: int(v) for k, v in recs.items() if k},
        recent_analyses=[to_summary(db, a) for a in recent],
    )


@router.get("/api/settings", response_model=SettingsOut, summary="Current analysis settings")
def get_settings_values(db: Session = Depends(get_db)):
    return SettingsOut(values=settings_service.get_settings_values(db), defaults=settings_service.DEFAULTS)


@router.put("/api/settings", response_model=SettingsOut, summary="Update analysis settings (validated)")
def update_settings_values(body: SettingsUpdate, db: Session = Depends(get_db)):
    return SettingsOut(values=settings_service.update_settings_values(db, body.values),
                       defaults=settings_service.DEFAULTS)


@router.delete("/api/settings", response_model=SettingsOut, summary="Reset settings to defaults")
def reset_settings_values(db: Session = Depends(get_db)):
    return SettingsOut(values=settings_service.reset_settings(db), defaults=settings_service.DEFAULTS)
