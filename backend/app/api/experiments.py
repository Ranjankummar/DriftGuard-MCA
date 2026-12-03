"""Research experiment endpoints: start a run (background), list runs, get results, bundled results."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.database import get_db
from app.schemas.analysis_schema import ExperimentRunOut
from app.services import experiment_service as svc

router = APIRouter(prefix="/api/experiments", tags=["Research experiments"])


class ExperimentRequest(BaseModel):
    name: str = Field(default="Experiment", max_length=200)
    dataset: Literal["synthetic", "electricity"] = "synthetic"
    tasks: list[Literal["classification", "regression"]] = Field(default_factory=lambda: ["classification", "regression"])
    designs: list[str] = Field(default_factory=lambda: list(svc.DESIGNS))
    strategies: list[str] = Field(default_factory=lambda: ["A", "B", "C", "C1", "Cs"])
    seeds: int = Field(default=3, ge=1, le=5)
    seed_start: int = Field(default=101, ge=0)
    persistence: int = Field(default=3, ge=1, le=10)
    period: int = Field(default=5, ge=1, le=20)


@router.post("/run", response_model=ExperimentRunOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Start a research experiment (runs in the background; poll /results/{id})")
def run_experiment(body: ExperimentRequest, background: BackgroundTasks, db: Session = Depends(get_db),
                   settings: Settings = Depends(get_settings)):
    cfg = svc.validate_request(body.model_dump())
    run = svc.create_run(db, body.name, cfg)
    background.add_task(svc.execute, run.id, settings)
    return run


@router.get("/results", response_model=list[ExperimentRunOut], summary="List experiment runs (newest first)")
def list_results(db: Session = Depends(get_db)):
    return svc.list_runs(db)


@router.get("/bundled", summary="Results produced by scripts/run_experiments.py (research/results)")
def bundled():
    return svc.bundled_results()


@router.get("/options", summary="Available designs, strategies and limits")
def options():
    return {"designs": list(svc.DESIGNS), "strategies": [{"key": s.key, "name": s.name, "kind": s.kind}
                                                         for s in svc.default_strategies()],
            "limits": svc.LIMITS}


@router.get("/results/{experiment_id}", response_model=ExperimentRunOut, summary="One experiment run")
def get_result(experiment_id: str, db: Session = Depends(get_db)):
    return svc.get_run(db, experiment_id)
