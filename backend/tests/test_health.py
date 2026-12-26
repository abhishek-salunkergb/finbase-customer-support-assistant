"""Tests for GET /health and core API error handling."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import build_service_container
from app.core.config import Settings
from app.core.exceptions import ConfigurationError, NotFoundError
from app.main import create_app
from tests.conftest import DeterministicTestEmbeddings


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    """GET /health returns 200 OK with expected service metadata and safe checks."""
    response = client.get("/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "FinBase Customer Support Assistant"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "test"
    assert "timestamp" in payload

    checks = payload["checks"]
    assert checks["configuration"]["status"] == "ok"
    assert checks["gemini"]["status"] == "not_configured"
    assert checks["qdrant"]["status"] == "ok"
    assert checks["embeddings"]["status"] == "ok"


def test_health_endpoint_masks_secrets_when_api_keys_set() -> None:
    """GET /health reports configured status without exposing API key values."""
    secret_gemini = "test-gemini-secret-value"
    secret_qdrant = "test-qdrant-secret-value"
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="test",
        GEMINI_API_KEY=secret_gemini,
        QDRANT_API_KEY=secret_qdrant,
    )
    app = create_app(settings=settings)

    with TestClient(app) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 200
    body_text = response.text
    assert secret_gemini not in body_text
    assert secret_qdrant not in body_text
    assert response.json()["checks"]["gemini"]["status"] == "ok"


def test_domain_exception_handler_formats_error_response(test_settings: Settings) -> None:
    """FinBaseError subclasses return structured ErrorResponse JSON payloads."""
    app = create_app(settings=test_settings)

    @app.get("/_test-not-found")
    async def trigger_not_found() -> None:
        raise NotFoundError("Policy record not found.", details={"policy_id": "FD-001"})

    with TestClient(app) as test_client:
        response = test_client.get("/_test-not-found", headers={"X-Request-ID": "req-123"})

    assert response.status_code == 404
    assert response.headers["X-Request-ID"] == "req-123"
    payload = response.json()
    assert payload["error_code"] == "NOT_FOUND"
    assert payload["message"] == "Policy record not found."
    assert payload["details"] == {"policy_id": "FD-001"}
    assert payload["request_id"] == "req-123"
    assert "timestamp" in payload


def test_cors_preflight_allows_vite_dev_origin(client: TestClient) -> None:
    """OPTIONS preflight from the Vite frontend origin is permitted on /api/v1/chat."""
    response = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_production_startup_fails_fast_when_stores_missing(tmp_path) -> None:
    """Production startup raises ConfigurationError instead of silently serving an empty KB."""
    prod_settings = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        GEMINI_API_KEY="prod-key-placeholder",
        PERSISTENT_STORAGE_DIR=str(tmp_path),
    )
    app = create_app(settings=prod_settings, embedding_service=DeterministicTestEmbeddings())

    with pytest.raises(ConfigurationError, match="Required production knowledge stores"):
        with TestClient(app):
            pass

    assert not (tmp_path / "data" / "structured" / "finbase_policies.db").exists()
    assert not (tmp_path / "storage" / "qdrant" / "collection").exists()
    assert not (tmp_path / "storage" / "bm25_index.json").exists()


def test_production_startup_succeeds_with_populated_stores(tmp_path) -> None:
    """Production startup succeeds and serves /health when persistent stores are indexed."""
    prod_settings = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        GEMINI_API_KEY="prod-key-placeholder",
        PERSISTENT_STORAGE_DIR=str(tmp_path),
    )
    seed_container = build_service_container(
        prod_settings,
        embedding_service=DeterministicTestEmbeddings(),
    )
    try:
        index_result = seed_container.knowledge_service.run_indexing(rebuild=False)
        assert index_result.consistency_verified is True
    finally:
        seed_container.close()

    app = create_app(settings=prod_settings, embedding_service=DeterministicTestEmbeddings())
    with TestClient(app) as prod_client:
        response = prod_client.get("/health")
    assert response.status_code == 200
    assert response.json()["environment"] == "production"
