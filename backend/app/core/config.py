"""
Central application configuration.

All settings can be overridden with environment variables (prefix DRIFTGUARD_) or a
`.env` file in the project root (see `.env.example`). Nothing secret is hard-coded.

`get_settings()` is used as a FastAPI dependency, so tests can swap in temporary
storage and a temporary database without touching real files.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> parents[3] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRIFTGUARD_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DriftGuard"
    app_version: str = "1.0.0"
    environment: str = "development"

    # Storage locations (created on demand)
    storage_dir: Path = PROJECT_ROOT / "storage"
    reports_dir: Path = PROJECT_ROOT / "reports"
    database_url: str | None = None          # default: sqlite file inside storage_dir

    # Upload limits (megabytes)
    max_model_size_mb: int = 100
    max_dataset_size_mb: int = 200

    # Frontend origins allowed to call the API (comma-separated in .env)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{(Path(self.storage_dir) / 'driftguard.db').as_posix()}"

    @property
    def models_dir(self) -> Path:
        return Path(self.storage_dir) / "models"

    @property
    def datasets_dir(self) -> Path:
        return Path(self.storage_dir) / "datasets"

    @property
    def analyses_dir(self) -> Path:
        return Path(self.reports_dir) / "analyses"

    @property
    def retraining_dir(self) -> Path:
        return Path(self.reports_dir) / "retraining"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        for d in (Path(self.storage_dir), self.models_dir, self.datasets_dir, Path(self.reports_dir),
                  self.analyses_dir, self.retraining_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
