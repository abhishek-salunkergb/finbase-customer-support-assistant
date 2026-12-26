"""Health-check response schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ComponentCheck(BaseModel):
    """Status of an individual subsystem or configuration readiness check."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "not_configured", "error"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    timestamp: datetime
    checks: dict[str, ComponentCheck]
