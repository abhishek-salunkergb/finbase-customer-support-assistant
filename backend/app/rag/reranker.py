"""Optional reranking interface for post-RRF candidate re-scoring."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class FusedCandidate:
    """Intermediate retrieval candidate produced by Reciprocal Rank Fusion."""

    clause_id: str
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
    retrieval_methods: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RerankResult:
    """Result returned by a reranker implementation."""

    candidates: list[FusedCandidate]
    reranking_applied: bool
    reranker_name: str | None = None


class BaseReranker(ABC):
    """Abstract interface allowing pluggable cross-encoder reranking in future phases."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of this reranker."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[FusedCandidate],
        *,
        top_k: int,
    ) -> RerankResult:
        """Optionally rerank fused candidates and truncate to top_k."""


class NoOpReranker(BaseReranker):
    """Default pass-through reranker used when RERANKING_ENABLED is False."""

    @property
    def name(self) -> str:
        return "disabled"

    def rerank(
        self,
        query: str,
        candidates: list[FusedCandidate],
        *,
        top_k: int,
    ) -> RerankResult:
        return RerankResult(
            candidates=candidates[:top_k],
            reranking_applied=False,
            reranker_name=None,
        )
