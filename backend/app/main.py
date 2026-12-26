"""FastAPI application factory and ASGI entrypoint."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import os
import time
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from .api.dependencies import (
    ServiceContainer,
    build_service_container,
    validate_production_stores,
)
from .api.router import api_router
from .core.config import Settings, get_settings
from .core.exceptions import register_exception_handlers
from .core.logging import configure_logging, get_logger, set_request_id
from .rag.embeddings import BaseEmbeddingService

logger = get_logger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure structured logging and log application lifecycle transitions."""
    settings: Settings = app.state.settings
    configure_logging(level=settings.LOG_LEVEL, log_format=settings.LOG_FORMAT)
    logger.info(
        "Application starting",
        extra={
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.ENVIRONMENT,
        },
    )
    container: ServiceContainer | None = getattr(app.state, "container", None)
    if settings.ENVIRONMENT == "production" and container is not None:
        try:
            validate_production_stores(container)
        except Exception:
            container.close()
            raise
    yield
    if container is not None:
        container.close()
    logger.info("Application shutting down", extra={"service": settings.APP_NAME})


def create_app(
    settings: Settings | None = None,
    *,
    embedding_service: BaseEmbeddingService | None = None,
    chat_model: BaseChatModel | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.LOG_LEVEL,
        log_format=resolved_settings.LOG_FORMAT,
    )

    app = FastAPI(
        title=resolved_settings.APP_NAME,
        version=resolved_settings.APP_VERSION,
        debug=resolved_settings.DEBUG,
        lifespan=_lifespan,
    )
    app.state.settings = resolved_settings
    app.state.container = build_service_container(
        resolved_settings,
        embedding_service=embedding_service,
        chat_model=chat_model,
    )

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        set_request_id(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "HTTP request handled",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": elapsed_ms,
                },
            )
            set_request_id(None)

        response.headers["X-Request-ID"] = request_id
        return response

    register_exception_handlers(app, debug=resolved_settings.DEBUG)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    app.include_router(api_router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, workers=1)
