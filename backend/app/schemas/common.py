"""Shared Pydantic schemas for API responses."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ErrorResponse(BaseModel):
    """Standardized error payload returned by exception handlers."""

    model_config = ConfigDict(frozen=True)

    error_code: str
    message: str
    details: dict[str, Any] | list[Any] | None = None
    request_id: str | None = None
    timestamp: datetime
