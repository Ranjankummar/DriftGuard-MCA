"""
Database engine and session handling (SQLite + SQLAlchemy 2.x).

One engine per database URL is created on first use (and its tables created).
`get_db` is a FastAPI dependency that depends on `get_settings`, so overriding the
settings in tests automatically gives a separate temporary database.
"""
from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from fastapi import Depends
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import Settings, get_settings


class Base(DeclarativeBase):
    pass


@lru_cache
def _engine_for(url: str) -> Engine:
    engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):          # enforce foreign keys in SQLite
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    from app.database import models  # noqa: F401  — registers the tables on Base
    Base.metadata.create_all(bind=engine)
    return engine


def get_engine(settings: Settings) -> Engine:
    settings.ensure_directories()
    return _engine_for(settings.db_url)


@lru_cache
def _session_factory(url: str) -> sessionmaker:
    return sessionmaker(bind=_engine_for(url), autoflush=False, expire_on_commit=False)


def get_db(settings: Settings = Depends(get_settings)) -> Generator[Session, None, None]:
    get_engine(settings)
    db = _session_factory(settings.db_url)()
    try:
        yield db
    finally:
        db.close()


def check_database(settings: Settings) -> bool:
    try:
        with get_engine(settings).connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def init_db(settings: Settings | None = None) -> None:
    get_engine(settings or get_settings())
