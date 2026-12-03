"""Analysis endpoints: run, list (history), detail, report, prediction download."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.database import get_db
from app.database.models import Analysis, MLModel
from app.schemas.analysis_schema import AnalysisCreate, AnalysisDetail, AnalysisList, AnalysisSummary
from app.schemas.report_schema import AnalysisReport
from app.services import analysis_records as svc
from app.services.pdf_report import render_pdf
from app.services.report_service import build_report

router = APIRouter(prefix="/api/analyses", tags=["Analyses"])


def to_summary(db: Session, a: Analysis) -> AnalysisSummary:
    s = AnalysisSummary.model_validate(a)
    m = db.get(MLModel, a.model_id)
    s.model_name = m.name if m else None
    return s


@router.post("", response_model=AnalysisDetail, status_code=status.HTTP_201_CREATED,
             summary="Run an analysis (validation, drift, predictions, performance, recommendation)",
             responses={422: {"description": "Inputs failed validation (the attempt is saved with status 'invalid')"}})
def create_analysis(body: AnalysisCreate, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    a = svc.create_analysis(db, settings, body.model_id, body.reference_dataset_id, body.new_dataset_id,
                            body.target, body.settings, body.model_version_id)
    detail = AnalysisDetail(**to_summary(db, a).model_dump(), config=a.config, result=svc.load_result(settings, a))
    if a.status == "invalid":
        return JSONResponse(status_code=422, content={"code": "validation_failed", "detail": a.error_message,
                                                      "analysis": detail.model_dump(mode="json")})
    if a.status == "failed":
        return JSONResponse(status_code=422, content={"code": "analysis_failed", "detail": a.error_message,
                                                      "analysis": detail.model_dump(mode="json")})
    return detail


@router.get("", response_model=AnalysisList, summary="Analysis history (newest first)")
def list_analyses(model_id: str | None = None, status_filter: str | None = Query(None, alias="status"),
                  limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    rows, total = svc.list_analyses(db, model_id, status_filter, limit, offset)
    return AnalysisList(total=total, items=[to_summary(db, a) for a in rows])


@router.get("/{analysis_id}", response_model=AnalysisDetail, summary="Full analysis result")
def get_analysis(analysis_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    a = svc.get_analysis(db, analysis_id)
    return AnalysisDetail(**to_summary(db, a).model_dump(), config=a.config, result=svc.load_result(settings, a))


@router.get("/{analysis_id}/report", response_model=AnalysisReport,
            summary="Comprehensive eight-section report as JSON (default) or PDF",
            responses={200: {"content": {"application/json": {}, "application/pdf": {}},
                             "description": "The report. With format=pdf, a PDF file download."}})
def get_report(analysis_id: str,
               format: Literal["json", "pdf"] = Query("json", description="json (default) or pdf"),  # noqa: A002
               download: bool = Query(False, description="JSON only: send as a file download"),
               db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    report = build_report(db, settings, analysis_id)
    name = f"driftguard_report_{analysis_id[:8]}"
    if format == "pdf":
        return Response(render_pdf(report), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})
    if download:
        return JSONResponse(jsonable_encoder(report),
                            headers={"Content-Disposition": f'attachment; filename="{name}.json"'})
    return report


@router.get("/{analysis_id}/predictions", summary="Download predictions as CSV",
            response_class=FileResponse)
def download_predictions(analysis_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    a = svc.get_analysis(db, analysis_id)
    return FileResponse(svc.predictions_path(settings, a), media_type="text/csv",
                        filename=f"driftguard_predictions_{analysis_id[:8]}.csv")
