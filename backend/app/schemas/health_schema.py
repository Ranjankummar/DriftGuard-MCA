"""Response schema for the health endpoint."""
from datetime import datetime

from pydantic import BaseModel


class ComponentStatus(BaseModel):
    database: str
    storage: str


class HealthResponse(BaseModel):
    status: str            # "ok" or "degraded"
    app_name: str
    version: str
    environment: str
    timestamp: datetime
    components: ComponentStatus
    library_versions: dict[str, str]
