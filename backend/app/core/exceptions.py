"""Domain exceptions and FastAPI exception handlers."""

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .logging import get_logger, get_request_id
from ..schemas.common import ErrorResponse

logger = get_logger(__name__)


class FinBaseError(Exception):
    """Base exception for all FinBase application errors."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details


class ConfigurationError(FinBaseError):
    """Raised when required application configuration is invalid or missing."""

    status_code = 500
    error_code = "CONFIGURATION_ERROR"


class ValidationError(FinBaseError):
    """Raised when domain-level input validation fails."""

    status_code = 422
    error_code = "VALIDATION_ERROR"


class NotFoundError(FinBaseError):
    """Raised when a requested resource cannot be found."""

    status_code = 404
    error_code = "NOT_FOUND"


class PolicyConflictError(FinBaseError):
    """Raised when conflicting policy rules prevent an unambiguous resolution."""

    status_code = 409
    error_code = "POLICY_CONFLICT"


class InsufficientEvidenceError(FinBaseError):
    """Raised when available evidence is insufficient to answer safely."""

    status_code = 422
    error_code = "INSUFFICIENT_EVIDENCE"


class ExternalServiceError(FinBaseError):
    """Raised when an upstream service (e.g., OpenAI, Qdrant) fails."""

    status_code = 502
    error_code = "EXTERNAL_SERVICE_ERROR"


def _build_error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    details: dict[str, Any] | list[Any] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        details=details,
        request_id=get_request_id(),
        timestamp=datetime.now(tz=timezone.utc),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def register_exception_handlers(app: FastAPI, *, debug: bool = False) -> None:
    """Attach structured exception handlers to the FastAPI application."""

    @app.exception_handler(FinBaseError)
    async def handle_finbase_error(
        request: Request, exc: FinBaseError
    ) -> JSONResponse:
        logger.warning(
            "Domain exception occurred",
            extra={
                "error_code": exc.error_code,
                "status_code": exc.status_code,
                "path": request.url.path,
            },
        )
        return _build_error_response(
            status_code=exc.status_code,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "Request validation failed",
            extra={"path": request.url.path, "error_count": len(exc.errors())},
        )
        return _build_error_response(
            status_code=422,
            error_code="REQUEST_VALIDATION_ERROR",
            message="Request payload or parameters failed validation.",
            details=jsonable_encoder(list(exc.errors())),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        logger.warning(
            "HTTP exception occurred",
            extra={"status_code": exc.status_code, "path": request.url.path},
        )
        return _build_error_response(
            status_code=exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception(
            "Unhandled server exception",
            extra={"path": request.url.path},
        )
        message = str(exc) if debug else "An unexpected internal error occurred."
        return _build_error_response(
            status_code=500,
            error_code="INTERNAL_SERVER_ERROR",
            message=message,
        )
