"""GET /api/health — confirms the API, database and storage are working."""
import os
from datetime import datetime, timezone
from pathlib import Path

import fastapi
import numpy
import pandas
import scipy
import sklearn
from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.database.database import check_database
from app.schemas.health_schema import ComponentStatus, HealthResponse

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    db_ok = check_database(settings)
    storage = Path(settings.storage_dir)
    storage_ok = storage.is_dir() and os.access(storage, os.W_OK)
    return HealthResponse(
        status="ok" if (db_ok and storage_ok) else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
        components=ComponentStatus(database="ok" if db_ok else "error", storage="ok" if storage_ok else "error"),
        library_versions={"fastapi": fastapi.__version__, "pandas": pandas.__version__, "numpy": numpy.__version__,
                          "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    )
