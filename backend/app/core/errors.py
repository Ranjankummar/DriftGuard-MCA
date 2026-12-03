"""
Application errors and how they map to HTTP responses.

    ValidationFailed  -> 400  (bad upload / unreadable file; includes a machine-readable code)
    NotFoundError     -> 404
    ConflictError     -> 409  (action not allowed in the current state)
    LifecycleError    -> 409  (invalid model-version transition)
    ConfigError       -> 422  (invalid thresholds / settings)
    RetrainingError   -> 422  (retraining impossible with this data)
    anything else     -> 500  generic message; details only in the server log

Messages are written for users and never include internal file paths.
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.ml.model_lifecycle import LifecycleError
from app.ml.retraining import RetrainingError
from app.ml.validation_report import ValidationFailed
from app.utils.logging_utils import get_logger

logger = get_logger("driftguard.errors")


class NotFoundError(Exception):
    def __init__(self, what: str, ident: str):
        super().__init__(f"{what} '{ident}' was not found.")
        self.message = str(self)


class ConflictError(Exception):
    def __init__(self, message: str, code: str = "conflict"):
        super().__init__(message)
        self.message, self.code = message, code


class ConfigError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _body(code: str, message: str, **extra) -> dict:
    return {"detail": message, "code": code, **extra}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ValidationFailed)
    async def _validation_failed(_: Request, exc: ValidationFailed):
        return JSONResponse(status_code=400, content=_body(exc.code, exc.message,
                                                           report=getattr(exc, "report", None)))

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError):
        return JSONResponse(status_code=404, content=_body("not_found", exc.message))

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError):
        return JSONResponse(status_code=409, content=_body(exc.code, exc.message))

    @app.exception_handler(LifecycleError)
    async def _lifecycle(_: Request, exc: LifecycleError):
        return JSONResponse(status_code=409, content=_body("invalid_transition", str(exc)))

    @app.exception_handler(ConfigError)
    async def _config(_: Request, exc: ConfigError):
        return JSONResponse(status_code=422, content=_body("invalid_configuration", exc.message))

    @app.exception_handler(RetrainingError)
    async def _retraining(_: Request, exc: RetrainingError):
        return JSONResponse(status_code=422, content=_body("retraining_not_possible", str(exc)))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content=_body("internal_error", "Internal server error. See server logs."))
