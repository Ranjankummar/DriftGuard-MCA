"""
DriftGuard FastAPI application entry point.

Run from the `backend` folder:
    uvicorn app.main:app --reload --port 8000

Interactive API docs: http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import analyses, dashboard, datasets, experiments, health, models, retraining
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.database.database import init_db
from app.services import experiment_service
from app.utils.logging_utils import configure_logging, get_logger

configure_logging()
logger = get_logger("driftguard")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_directories()
    init_db(settings)
    if (n := experiment_service.mark_interrupted_runs(settings)):
        logger.warning("Marked %d interrupted experiment run(s) as failed", n)
    logger.info("DriftGuard API started (env=%s)", settings.environment)
    yield
    logger.info("DriftGuard API stopped")


app = FastAPI(
    title="DriftGuard API",
    description=(
        "An Explainable Framework for ML Model Drift Detection and Adaptive Retraining.\n\n"
        "**Security note:** model files (.joblib) can execute code when loaded. Upload trusted models only."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_error_handlers(app)

for r in (health, models, datasets, analyses, retraining, experiments, dashboard):
    app.include_router(r.router)


@app.get("/", include_in_schema=False)
def root():
    return {"message": "DriftGuard API is running. See /docs for documentation."}
