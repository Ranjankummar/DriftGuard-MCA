"""
Research experiments through the API.

POST creates an ExperimentRun row (status "running") and runs the simulation in a background
task, so the request returns immediately; the frontend polls for the result. Only one
experiment may run at a time (they are CPU-heavy on a single machine).
Full results go to reports/experiments/<id>.json; the database keeps the summary.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, Settings
from app.core.errors import ConfigError, ConflictError, NotFoundError
from app.database.database import _session_factory, get_engine
from app.database.models import ExperimentRun
from app.ml.experiments import SimulationConfig, Stream, default_strategies, run_suite, synthetic_stream
from app.ml.real_data import (
    CATEGORICAL, NUMERIC, TARGET, DatasetUnavailable, electricity_windows, load_electricity, verify_electricity,
)
from app.utils.file_utils import safe_join
from app.utils.logging_utils import get_logger

logger = get_logger("driftguard.experiments")

DESIGNS = {
    "covariate_stable": ("covariate", "stable"), "covariate_sudden": ("covariate", "sudden"),
    "covariate_gradual": ("covariate", "gradual"), "covariate_repeated": ("covariate", "repeated"),
    "concept_sudden": ("concept", "sudden"),
}
LIMITS = {"max_seeds": 5, "max_streams": 10}


def experiments_dir(settings: Settings) -> Path:
    d = Path(settings.reports_dir) / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def validate_request(req: dict[str, Any]) -> dict[str, Any]:
    dataset = req.get("dataset", "synthetic")
    if dataset not in ("synthetic", "electricity"):
        raise ConfigError("dataset must be 'synthetic' or 'electricity'.")
    tasks = req.get("tasks") or ["classification", "regression"]
    designs = req.get("designs") or list(DESIGNS)
    if not set(tasks) <= {"classification", "regression"} or not tasks:
        raise ConfigError("tasks must be a non-empty subset of classification/regression.")
    if not set(designs) <= set(DESIGNS) or not designs:
        raise ConfigError(f"designs must be a non-empty subset of {list(DESIGNS)}.")
    seeds = int(req.get("seeds", 3))
    persistence, period = int(req.get("persistence", 3)), int(req.get("period", 5))
    if not 1 <= seeds <= LIMITS["max_seeds"]:
        raise ConfigError(f"seeds must be between 1 and {LIMITS['max_seeds']}.")
    if not (1 <= persistence <= 10 and 1 <= period <= 20):
        raise ConfigError("persistence must be 1–10 and period 1–20.")
    keys = req.get("strategies") or ["A", "B", "C", "C1", "Cs"]
    known = {s.key for s in default_strategies(period, persistence)}
    if not set(keys) <= known or not keys:
        raise ConfigError(f"strategies must be a non-empty subset of {sorted(known)}.")
    n_streams = 1 if dataset == "electricity" else len(tasks) * len(designs)
    if n_streams > LIMITS["max_streams"]:
        raise ConfigError(f"At most {LIMITS['max_streams']} streams per experiment.")
    return {"dataset": dataset, "tasks": tasks, "designs": designs, "seeds": seeds, "seed_start": int(req.get("seed_start", 101)),
            "persistence": persistence, "period": period, "strategies": keys}


def mark_interrupted_runs(settings: Settings) -> int:
    """At start-up no experiment can be running, so any row still marked 'running' was cut off by a
    restart. Mark it failed; otherwise it would block every new run with a 409 forever."""
    db = _session_factory(settings.db_url)()
    try:
        stale = list(db.scalars(select(ExperimentRun).where(ExperimentRun.status == "running")))
        for run in stale:
            run.status = "failed"
            run.error_message = "Interrupted: the server stopped before the experiment finished. Start it again."
        db.commit()
        return len(stale)
    finally:
        db.close()


def create_run(db: Session, name: str, cfg: dict) -> ExperimentRun:
    if db.scalar(select(ExperimentRun).where(ExperimentRun.status == "running")) is not None:
        raise ConflictError("Another experiment is still running. Wait for it to finish.", "experiment_running")
    run = ExperimentRun(name=name[:200] or "Experiment", status="running", config=cfg)
    db.add(run)
    db.commit()
    return run


def execute(run_id: str, settings: Settings) -> None:
    """Background task: run the experiment and store the outcome (own database session)."""
    get_engine(settings)
    db = _session_factory(settings.db_url)()
    run = db.get(ExperimentRun, run_id)
    cfg = run.config
    t0 = time.perf_counter()
    try:
        strategies = [s for s in default_strategies(cfg["period"], cfg["persistence"]) if s.key in cfg["strategies"]]
        seeds = list(range(cfg["seed_start"], cfg["seed_start"] + cfg["seeds"]))
        if cfg["dataset"] == "electricity":
            df = load_electricity(PROJECT_ROOT / "data" / "real" / "electricity.csv")
            check = verify_electricity(df)
            if not check["ok"]:
                raise DatasetUnavailable("The Electricity dataset failed verification: " +
                                         "; ".join(c["detail"] for c in check["checks"] if not c["passed"]))
            windows = electricity_windows(df)
            factory = lambda s: [Stream("electricity/weekly", "classification", windows, NUMERIC, CATEGORICAL,  # noqa: E731
                                        TARGET, None, None, False, "OpenML 151")]
            sim = SimulationConfig(initial_windows=4, train_windows=4, algorithm="random_forest")
        else:
            factory = lambda s: [synthetic_stream(t, DESIGNS[d][1], DESIGNS[d][0], s)  # noqa: E731
                                 for t in cfg["tasks"] for d in cfg["designs"]]
            sim = SimulationConfig()
        res = run_suite(factory, seeds, strategies, sim)
        res["experiment_type"] = "real-world experiment" if cfg["dataset"] == "electricity" else "synthetic controlled experiment"
        path = safe_join(experiments_dir(settings), f"{run.id}.json")
        path.write_text(json.dumps(res, default=str), encoding="utf-8")
        run.summary = {"experiment_type": res["experiment_type"], "summary": res["summary"],
                       "comparisons": res["comparisons"], "runs": len(res["runs"]), "seeds": seeds}
        run.result_file, run.status = path.name, "completed"
    except DatasetUnavailable as exc:
        run.status, run.error_message = "failed", str(exc)
    except Exception:  # noqa: BLE001
        logger.exception("Experiment %s failed", run_id)
        run.status, run.error_message = "failed", "The experiment failed unexpectedly. See server logs."
    finally:
        run.duration_seconds = round(time.perf_counter() - t0, 1)
        db.commit()
        db.close()


def get_run(db: Session, run_id: str) -> ExperimentRun:
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError("Experiment run", run_id)
    return run


def list_runs(db: Session) -> list[ExperimentRun]:
    return list(db.scalars(select(ExperimentRun).order_by(ExperimentRun.created_at.desc())))


def bundled_results() -> list[dict]:
    """Results produced by scripts/run_experiments.py (research/results/*/results.json), summaries only."""
    out = []
    for p in sorted((PROJECT_ROOT / "research" / "results").glob("*/results.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"id": f"bundled:{p.parent.name}", "name": p.parent.name, "experiment_type": d.get("experiment_type"),
                    "created_at": d.get("created_at"), "seeds": d.get("config", {}).get("seeds"),
                    "summary": d.get("summary"), "comparisons": d.get("comparisons"),
                    "runtime_seconds": d.get("runtime_seconds"),
                    "dataset_verification": d.get("dataset_verification")})
    return out
