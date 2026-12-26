"""Hybrid retrieval combining dense Qdrant search, BM25 keyword search, and RRF."""

from dataclasses import dataclass
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from ..ingestion.normalizer import normalize_currency_text
from ..repositories.qdrant_store import QdrantPolicyRepository
from .bm25 import BM25PolicyRetriever
from .reranker import BaseReranker, FusedCandidate, NoOpReranker, RerankResult


def normalize_search_query(query: str) -> str:
    """Normalize whitespace and unambiguous corrupted currency prefixes in user queries."""
    collapsed = re.sub(r"\s+", " ", query).strip()
    return normalize_currency_text(collapsed).normalized_text


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[FusedCandidate]:
    """Combine dense and BM25 rankings using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")

    merged: dict[str, FusedCandidate] = {}

    for item in dense_results:
        cid = item["clause_id"]
        rank = int(item["dense_rank"])
        score = float(item["dense_score"])
        cand = merged.get(cid)
        if cand is None:
            cand = FusedCandidate(clause_id=cid, rrf_score=0.0)
            merged[cid] = cand
        cand.dense_score = score
        cand.dense_rank = rank
        cand.rrf_score += 1.0 / (rrf_k + rank)
        if "dense" not in cand.retrieval_methods:
            cand.retrieval_methods.append("dense")

    for item in bm25_results:
        cid = item["clause_id"]
        rank = int(item["bm25_rank"])
        score = float(item["bm25_score"])
        cand = merged.get(cid)
        if cand is None:
            cand = FusedCandidate(clause_id=cid, rrf_score=0.0)
            merged[cid] = cand
        cand.bm25_score = score
        cand.bm25_rank = rank
        cand.rrf_score += 1.0 / (rrf_k + rank)
        if "bm25" not in cand.retrieval_methods:
            cand.retrieval_methods.append("bm25")

    ranked = sorted(
        merged.values(),
        key=lambda c: (
            -round(c.rrf_score, 12),
            -(c.dense_score if c.dense_score is not None else -1.0),
            -(c.bm25_score if c.bm25_score is not None else -1.0),
            c.clause_id,
        ),
    )
    return ranked[:top_k] if top_k is not None else ranked


@dataclass(frozen=True)
class HybridSearchOutput:
    """Raw fused output prior to SQLite policy-aware validation."""

    normalized_query: str
    candidates: list[FusedCandidate]
    dense_candidates_found: int
    bm25_candidates_found: int
    total_unique_candidates: int
    reranking_applied: bool
    reranker_name: str | None


class HybridRetriever:
    """Coordinates dense Qdrant search, BM25 keyword search, RRF fusion, and optional reranking."""

    def __init__(
        self,
        *,
        qdrant_store: QdrantPolicyRepository,
        bm25_retriever: BM25PolicyRetriever,
        reranker: BaseReranker | None = None,
        default_rrf_k: int = 60,
        reranking_enabled: bool = False,
    ) -> None:
        self.qdrant_store = qdrant_store
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker or NoOpReranker()
        self.default_rrf_k = default_rrf_k
        self.reranking_enabled = reranking_enabled

    def search_dense_only(
        self,
        query: str,
        *,
        top_k: int = 10,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> list[FusedCandidate]:
        """Run dense Qdrant search independently."""
        norm_q = normalize_search_query(query)
        dense_hits = self.qdrant_store.search_dense(
            norm_q,
            top_k=top_k,
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )
        return [
            FusedCandidate(
                clause_id=h["clause_id"],
                rrf_score=0.0,
                dense_score=h["dense_score"],
                dense_rank=h["dense_rank"],
                retrieval_methods=["dense"],
            )
            for h in dense_hits
        ]

    def search_bm25_only(
        self,
        query: str,
        *,
        top_k: int = 10,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> list[FusedCandidate]:
        """Run BM25 keyword search independently."""
        norm_q = normalize_search_query(query)
        bm25_hits = self.bm25_retriever.search(
            norm_q,
            top_k=top_k,
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )
        return [
            FusedCandidate(
                clause_id=h["clause_id"],
                rrf_score=0.0,
                bm25_score=h["bm25_score"],
                bm25_rank=h["bm25_rank"],
                retrieval_methods=["bm25"],
            )
            for h in bm25_hits
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rrf_k: int | None = None,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> HybridSearchOutput:
        """Execute hybrid dense + BM25 search, RRF fusion, and optional reranking."""
        norm_q = normalize_search_query(query)
        effective_rrf_k = rrf_k or self.default_rrf_k

        dense_hits = self.qdrant_store.search_dense(
            norm_q,
            top_k=dense_top_k,
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )
        bm25_hits = self.bm25_retriever.search(
            norm_q,
            top_k=bm25_top_k,
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )

        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, rrf_k=effective_rrf_k)
        total_unique = len(fused)

        if self.reranking_enabled:
            rerank_out: RerankResult = self.reranker.rerank(norm_q, fused, top_k=top_k)
            final_candidates = rerank_out.candidates
            reranking_applied = rerank_out.reranking_applied
            reranker_name = rerank_out.reranker_name
        else:
            final_candidates = fused[:top_k]
            reranking_applied = False
            reranker_name = None

        return HybridSearchOutput(
            normalized_query=norm_q,
            candidates=final_candidates,
            dense_candidates_found=len(dense_hits),
            bm25_candidates_found=len(bm25_hits),
            total_unique_candidates=total_unique,
            reranking_applied=reranking_applied,
            reranker_name=reranker_name,
        )


class FinBaseLangChainRetriever(BaseRetriever):
    """LangChain BaseRetriever adapter exposing FinBase HybridRetriever to LangChain workflows."""

    hybrid_retriever: HybridRetriever
    policy_db: Any
    top_k: int = 5

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        hybrid_out = self.hybrid_retriever.search(query, top_k=self.top_k)
        clause_ids = [c.clause_id for c in hybrid_out.candidates]
        clauses_map = self.policy_db.get_clauses_by_ids(clause_ids)
        docs: list[Document] = []
        for cand in hybrid_out.candidates:
            cl = clauses_map.get(cand.clause_id)
            if cl is None:
                continue
            docs.append(
                Document(
                    page_content=cl.normalized_text,
                    metadata={
                        "clause_id": cl.clause_id,
                        "document_code": cl.document.document_code,
                        "section_number": cl.section_number,
                        "page_number": cl.page_number,
                        "rrf_score": cand.rrf_score,
                        "dense_score": cand.dense_score,
                        "bm25_score": cand.bm25_score,
                        "is_uncertain": cl.is_uncertain,
                    },
                )
            )
        return docs
