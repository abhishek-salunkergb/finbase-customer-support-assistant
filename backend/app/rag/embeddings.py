"""Embedding service abstractions and OpenAI API embedding integration."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings

from app.core.exceptions import ConfigurationError, ExternalServiceError

logger = logging.getLogger(__name__)


class BaseEmbeddingService(Embeddings, ABC):
    """Abstract embedding interface extending LangChain Embeddings for Qdrant compatibility."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured embedding model identifier."""

    @property
    @abstractmethod
    def expected_dimension(self) -> int:
        """Expected embedding vector dimension."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the embedding client has been initialized."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Execution backend label (e.g., 'openai-api')."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts into normalized dense vectors."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query into a normalized dense vector."""


class OpenAIEmbeddingService(BaseEmbeddingService):
    """Lightweight OpenAI embedding service via LangChain (zero local PyTorch/model RAM)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "text-embedding-3-small",
        expected_dimension: int = 1536,
        batch_size: int = 100,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._model_name = model_name
        self._expected_dimension = expected_dimension
        self._batch_size = max(1, batch_size)
        self._backend: Embeddings | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def expected_dimension(self) -> int:
        return self._expected_dimension

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    @property
    def device(self) -> str:
        return "openai-api"

    def _get_backend(self) -> Embeddings:
        if self._backend is not None:
            return self._backend

        if not self._api_key:
            raise ConfigurationError(
                "OpenAI API key is not configured for embeddings. Set OPENAI_API_KEY in your environment."
            )

        try:
            from langchain_openai import OpenAIEmbeddings

            logger.info(
                "Initializing OpenAI embedding client",
                extra={
                    "model_name": self._model_name,
                    "expected_dimension": self._expected_dimension,
                    "batch_size": self._batch_size,
                },
            )
            self._backend = OpenAIEmbeddings(
                model=self._model_name,
                api_key=self._api_key,
                dimensions=self._expected_dimension,
            )
            return self._backend
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception(
                "Failed to initialize OpenAI embedding client",
                extra={"model_name": self._model_name},
            )
            raise ExternalServiceError(
                f"Failed to initialize OpenAI embedding model '{self._model_name}': {exc}",
                details={"model_name": self._model_name},
            ) from exc

    def _l2_normalize(self, vector: list[float]) -> list[float]:
        if len(vector) != self._expected_dimension:
            raise ExternalServiceError(
                f"Embedding dimension mismatch for '{self._model_name}': "
                f"expected {self._expected_dimension}, got {len(vector)}.",
                details={
                    "expected_dimension": self._expected_dimension,
                    "actual_dimension": len(vector),
                },
            )
        norm = math.sqrt(sum(v * v for v in vector))
        if norm <= 0.0:
            raise ExternalServiceError(
                f"Received zero-norm embedding vector from '{self._model_name}'."
            )
        if 0.999 <= norm <= 1.001:
            return list(vector)
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of policy texts into L2-normalized vectors via OpenAI Embeddings API."""
        if not texts:
            return []
        backend = self._get_backend()
        all_vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                raw_vectors = backend.embed_documents(batch)
                if len(raw_vectors) != len(batch):
                    raise ExternalServiceError(
                        f"Embedding count mismatch: sent {len(batch)} texts, received {len(raw_vectors)} vectors."
                    )
                for vector in raw_vectors:
                    all_vectors.append(self._l2_normalize(vector))
        except (ConfigurationError, ExternalServiceError):
            raise
        except Exception as exc:
            logger.exception("OpenAI document embedding request failed")
            raise ExternalServiceError(
                f"OpenAI document embedding failed: {exc}",
                details={"model_name": self._model_name},
            ) from exc
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query into an L2-normalized vector via OpenAI Embeddings API."""
        backend = self._get_backend()
        try:
            raw_vector = backend.embed_query(text)
            return self._l2_normalize(raw_vector)
        except (ConfigurationError, ExternalServiceError):
            raise
        except Exception as exc:
            logger.exception("OpenAI query embedding request failed")
            raise ExternalServiceError(
                f"OpenAI query embedding failed: {exc}",
                details={"model_name": self._model_name},
            ) from exc
