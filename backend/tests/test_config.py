"""Tests for environment-driven Pydantic v2 configuration validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_defaults_and_empty_secrets_normalized() -> None:
    """Empty secret strings normalize to None and defaults validate cleanly."""
    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="   ",
        QDRANT_API_KEY="",
        LOG_LEVEL="debug",
    )

    assert settings.GEMINI_API_KEY is None
    assert settings.QDRANT_API_KEY is None
    assert settings.has_gemini_api_key is False
    assert settings.has_qdrant_api_key is False
    assert settings.LOG_LEVEL == "DEBUG"
    assert settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"


def test_settings_mask_secret_values_in_repr() -> None:
    """SecretStr prevents API keys from leaking in repr or string output."""
    secret = "super-secret-api-key"
    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY=secret,
        QDRANT_API_KEY="qdrant-secret",
    )

    assert settings.has_gemini_api_key is True
    assert settings.has_qdrant_api_key is True
    assert secret not in repr(settings)
    assert "qdrant-secret" not in repr(settings)


def test_invalid_log_level_raises_validation_error() -> None:
    """Unsupported LOG_LEVEL values fail fast during settings validation."""
    with pytest.raises(ValidationError, match="LOG_LEVEL"):
        Settings(_env_file=None, LOG_LEVEL="VERBOSE")


def test_invalid_qdrant_url_raises_validation_error() -> None:
    """Malformed QDRANT_URL values fail validation."""
    with pytest.raises(ValidationError, match="QDRANT_URL"):
        Settings(_env_file=None, QDRANT_URL="ftp://invalid-host:6333")


def test_memory_qdrant_url_is_allowed() -> None:
    """Embedded ':memory:' Qdrant URL is accepted for local/test runs."""
    settings = Settings(_env_file=None, QDRANT_URL=":memory:")
    assert settings.QDRANT_URL == ":memory:"


def test_empty_model_names_raise_validation_error() -> None:
    """Blank GEMINI_MODEL or EMBEDDING_MODEL values fail validation."""
    with pytest.raises(ValidationError, match="Model identifier"):
        Settings(_env_file=None, GEMINI_MODEL="   ")

    with pytest.raises(ValidationError, match="Model identifier"):
        Settings(_env_file=None, EMBEDDING_MODEL="")


def test_production_requires_gemini_api_key() -> None:
    """Production environment enforces presence of GEMINI_API_KEY."""
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, ENVIRONMENT="production", GEMINI_API_KEY=None)

    prod_settings = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        GEMINI_API_KEY="prod-key-placeholder",
    )
    assert prod_settings.has_gemini_api_key is True


def test_cors_origins_parses_comma_separated_and_json_strings() -> None:
    """CORS_ORIGINS accepts both comma-separated Render strings and JSON arrays."""
    csv_settings = Settings(
        _env_file=None,
        CORS_ORIGINS="https://finbase-support.vercel.app/, http://localhost:5173 ",
    )
    assert csv_settings.CORS_ORIGINS == [
        "https://finbase-support.vercel.app",
        "http://localhost:5173",
    ]

    json_settings = Settings(
        _env_file=None,
        CORS_ORIGINS='["https://finbase.example.com/"]',
    )
    assert json_settings.CORS_ORIGINS == ["https://finbase.example.com"]


def test_persistent_storage_dir_resolves_runtime_stores(tmp_path) -> None:
    """PERSISTENT_STORAGE_DIR redirects SQLite/Qdrant/BM25 while keeping repo data under PROJECT_ROOT."""
    settings = Settings(
        _env_file=None,
        PERSISTENT_STORAGE_DIR=str(tmp_path),
    )

    assert settings.resolve_storage_path(settings.SQLITE_DB_PATH) == (
        tmp_path / "data" / "structured" / "finbase_policies.db"
    )
    assert settings.resolve_storage_path(settings.QDRANT_LOCAL_PATH) == (
        tmp_path / "storage" / "qdrant"
    )
    assert settings.resolve_storage_path(settings.BM25_INDEX_PATH) == (
        tmp_path / "storage" / "bm25_index.json"
    )
    assert settings.resolve_path(settings.PROCESSED_DIR).name == "processed"
    assert settings.resolve_path(settings.PROCESSED_DIR).parent != tmp_path

    explicit_db = tmp_path / "custom.db"
    override_settings = Settings(
        _env_file=None,
        PERSISTENT_STORAGE_DIR=str(tmp_path),
        SQLITE_DB_PATH=str(explicit_db),
    )
    assert override_settings.resolve_storage_path(override_settings.SQLITE_DB_PATH) == explicit_db
