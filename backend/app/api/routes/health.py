"""Health-check endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ...core.config import Settings, get_settings
from ...schemas.health import ComponentCheck, HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and configuration readiness check",
)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health metadata and non-secret configuration readiness checks."""
    checks = {
        "configuration": ComponentCheck(status="ok"),
        "openai": ComponentCheck(
            status="ok" if settings.has_openai_api_key else "not_configured",
            detail=f"model={settings.OPENAI_MODEL}",
        ),
        "qdrant": ComponentCheck(
            status="ok",
            detail=(
                f"mode={settings.QDRANT_MODE}, collection={settings.QDRANT_COLLECTION_NAME}"
                if settings.QDRANT_MODE != "server"
                else f"mode=server, url={settings.QDRANT_URL}"
            ),
        ),
        "embeddings": ComponentCheck(
            status="ok",
            detail=f"model={settings.EMBEDDING_MODEL}",
        ),
    }

    return HealthResponse(
        status="ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=datetime.now(tz=timezone.utc),
        checks=checks,
    )
