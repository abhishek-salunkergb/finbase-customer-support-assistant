"""Local BGE embedding service integrated with LangChain HuggingFaceEmbeddings."""

from abc import ABC, abstractmethod
import math

from langchain_core.embeddings import Embeddings

from ..core.exceptions import ExternalServiceError
from ..core.logging import get_logger

logger = get_logger(__name__)


class BaseEmbeddingService(Embeddings, ABC):
    """Abstract LangChain-compatible embedding interface with runtime dimension checks."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return configured embedding model identifier."""

    @property
    @abstractmethod
    def expected_dimension(self) -> int:
        """Return expected embedding vector dimension."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the underlying embedding model is initialized in memory."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Return resolved compute device ('cpu' or 'cuda')."""


class BgeEmbeddingService(BaseEmbeddingService):
    """Deterministic local BGE embedding service using LangChain HuggingFaceEmbeddings."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        expected_dimension: int = 384,
        device: str = "auto",
        batch_size: int = 32,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
    ) -> None:
        self._model_name = model_name
        self._expected_dimension = expected_dimension
        self._batch_size = batch_size
        self._query_instruction = query_instruction
        self._device = self._resolve_device(device)
        self._backend: Embeddings | None = None

    @staticmethod
    def _resolve_device(requested_device: str) -> str:
        if requested_device != "auto":
            return requested_device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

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
        return self._device

    def _get_backend(self) -> Embeddings:
        if self._backend is not None:
            return self._backend
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            logger.info(
                "Loading local embedding model",
                extra={
                    "model_name": self._model_name,
                    "device": self._device,
                    "batch_size": self._batch_size,
                },
            )
            backend = HuggingFaceEmbeddings(
                model_name=self._model_name,
                model_kwargs={"device": self._device},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "batch_size": self._batch_size,
                },
                query_encode_kwargs={
                    "normalize_embeddings": True,
                    "prompt": self._query_instruction,
                },
            )
            # Runtime dimension and normalization sanity check
            probe = backend.embed_query("FinBase policy dimension verification")
            self._validate_vector(probe)
            self._backend = backend
            return backend
        except ExternalServiceError:
            raise
        except Exception as exc:
            logger.exception(
                "Failed to load BGE embedding model",
                extra={"model_name": self._model_name, "device": self._device},
            )
            raise ExternalServiceError(
                f"Failed to load embedding model '{self._model_name}': {exc}",
                details={"model_name": self._model_name, "device": self._device},
            ) from exc

    def _validate_vector(self, vector: list[float]) -> None:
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
        if not (0.95 <= norm <= 1.05):
            raise ExternalServiceError(
                f"Embedding vector is not L2-normalized (norm={norm:.4f})."
            )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of policy texts with normalization and dimension validation."""
        if not texts:
            return []
        backend = self._get_backend()
        vectors = backend.embed_documents(texts)
        if len(vectors) != len(texts):
            raise ExternalServiceError(
                f"Embedding count mismatch: sent {len(texts)} texts, received {len(vectors)} vectors."
            )
        if vectors:
            self._validate_vector(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query using the configured BGE query instruction."""
        backend = self._get_backend()
        vector = backend.embed_query(text)
        self._validate_vector(vector)
        return vector
