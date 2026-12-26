"""Shared pytest fixtures for backend tests."""

from collections.abc import Iterator
import hashlib
import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.rag.bm25 import tokenize_financial_text  # noqa: E402
from app.rag.embeddings import BaseEmbeddingService  # noqa: E402


class DeterministicTestEmbeddings(BaseEmbeddingService):
    """Lightweight deterministic bag-of-tokens embedding test double for fast offline tests."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return f"test-deterministic-hash-{self._dim}"

    @property
    def expected_dimension(self) -> int:
        return self._dim

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def device(self) -> str:
        return "cpu"

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in tokenize_financial_text(text) or ["_empty_"]:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


@pytest.fixture()
def test_settings() -> Settings:
    """Return isolated Settings for unit/API testing without reading local .env files."""
    return Settings(
        _env_file=None,
        ENVIRONMENT="test",
        LOG_LEVEL="INFO",
        LOG_FORMAT="json",
        GEMINI_API_KEY=None,
        GEMINI_MODEL="gemini-2.5-flash",
        QDRANT_URL="http://localhost:6333",
        QDRANT_API_KEY=None,
        EMBEDDING_MODEL="BAAI/bge-small-en-v1.5",
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Yield a FastAPI TestClient configured with isolated test settings."""
    get_settings.cache_clear()
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()
