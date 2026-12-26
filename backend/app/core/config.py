"""Application configuration loaded from environment variables."""

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Settings(BaseSettings):
    """Typed, environment-driven settings for the FinBase backend."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    APP_NAME: str = "FinBase Customer Support Assistant"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False
    CORS_ORIGINS: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Logging
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_FORMAT: Literal["json", "text"] = "json"

    # Gemini LLM configuration
    GOOGLE_API_KEY: SecretStr | None = None
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TEMPERATURE: float = 0.0
    GEMINI_TIMEOUT_SECONDS: float = 30.0
    GEMINI_MAX_RETRIES: int = 2

    # Qdrant vector store configuration
    QDRANT_MODE: Literal["local", "server", "memory"] = "local"
    QDRANT_LOCAL_PATH: str = "storage/qdrant"
    QDRANT_COLLECTION_NAME: str = "finbase_policy_clauses"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: SecretStr | None = None

    # Structured Policy Database & Ingestion Artifact Paths
    PERSISTENT_STORAGE_DIR: str | None = None
    SQLITE_DB_PATH: str = "data/structured/finbase_policies.db"
    BM25_INDEX_PATH: str = "storage/bm25_index.json"
    PROCESSED_DIR: str = "data/processed"
    STRUCTURED_DIR: str = "data/structured"

    # Embedding model configuration
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "auto"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DIMENSION: int = 384
    BGE_QUERY_INSTRUCTION: str = "Represent this sentence for searching relevant passages: "

    # Hybrid Retrieval & RRF configuration
    DENSE_TOP_K: int = 20
    BM25_TOP_K: int = 20
    RETRIEVAL_TOP_K: int = 5
    RRF_K: int = 60
    RERANKING_ENABLED: bool = False

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().upper()
            if normalized not in VALID_LOG_LEVELS:
                raise ValueError(
                    f"LOG_LEVEL must be one of {', '.join(VALID_LOG_LEVELS)}; got '{value}'."
                )
            return normalized
        return value

    @field_validator("LOG_FORMAT", mode="before")
    @classmethod
    def normalize_log_format(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON must be a list of origin URLs.")
                items = [str(item) for item in parsed]
            else:
                items = stripped.split(",")
            return [item.strip().rstrip("/") for item in items if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip().rstrip("/") for item in value if str(item).strip()]
        return value

    @field_validator("PERSISTENT_STORAGE_DIR", mode="before")
    @classmethod
    def normalize_persistent_storage_dir(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned if cleaned else None
        return value

    @field_validator("GOOGLE_API_KEY", "GEMINI_API_KEY", "QDRANT_API_KEY", mode="before")
    @classmethod
    def empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("GEMINI_MODEL", "EMBEDDING_MODEL")
    @classmethod
    def validate_non_empty_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model identifier must not be empty.")
        return cleaned

    @field_validator("QDRANT_URL")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("QDRANT_URL must not be empty.")
        if cleaned == ":memory:":
            return cleaned
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "QDRANT_URL must be an http(s) URL with a host or ':memory:'."
            )
        return cleaned

    @model_validator(mode="after")
    def validate_environment_requirements(self) -> "Settings":
        if self.ENVIRONMENT == "production" and not self.has_gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required when ENVIRONMENT is 'production'."
            )
        return self

    @property
    def resolved_gemini_api_key(self) -> str | None:
        """Return configured Gemini API key from GOOGLE_API_KEY or GEMINI_API_KEY."""
        for candidate in (self.GOOGLE_API_KEY, self.GEMINI_API_KEY):
            if candidate is not None:
                cleaned = candidate.get_secret_value().strip()
                if cleaned:
                    return cleaned
        return None

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return self.resolved_gemini_api_key is not None

    @property
    def has_qdrant_api_key(self) -> bool:
        """Return True if a non-empty Qdrant API key is configured."""
        return (
            self.QDRANT_API_KEY is not None
            and bool(self.QDRANT_API_KEY.get_secret_value().strip())
        )

    @property
    def persistent_storage_root(self) -> Path | None:
        """Return resolved persistent storage directory if configured, else None."""
        if not self.PERSISTENT_STORAGE_DIR:
            return None
        return self.resolve_path(self.PERSISTENT_STORAGE_DIR)

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a workspace-relative path against PROJECT_ROOT safely."""
        candidate = Path(raw_path)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)

    def resolve_storage_path(self, raw_path: str) -> Path:
        """Resolve runtime storage paths under PERSISTENT_STORAGE_DIR when configured."""
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        base_dir = self.persistent_storage_root or PROJECT_ROOT
        return base_dir / candidate


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
