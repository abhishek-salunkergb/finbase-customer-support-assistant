"""Policy-aware hybrid retrieval service."""

from ..core.config import Settings
from ..rag.hybrid import HybridRetriever
from ..rag.validator import PolicyEvidenceValidator
from ..schemas.retrieval import (
    RetrievalMetadata,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
)


class RetrievalService:
    """Executes hybrid retrieval + RRF + policy-aware evidence validation."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        validator: PolicyEvidenceValidator,
        settings: Settings,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.validator = validator
        self.settings = settings

    def search(self, request: RetrievalSearchRequest) -> RetrievalSearchResponse:
        """Run hybrid retrieval with optional metadata filters and policy validation."""
        dense_top_k = request.dense_top_k or self.settings.DENSE_TOP_K
        bm25_top_k = request.bm25_top_k or self.settings.BM25_TOP_K

        hybrid_out = self.hybrid_retriever.search(
            request.query,
            top_k=request.top_k,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rrf_k=self.settings.RRF_K,
            document_filter=request.document_filter,
            section_filter=request.section_filter,
            clause_type_filter=request.clause_type_filter,
            effective_date_filter=request.effective_date_filter,
        )

        validated_items, missing_warnings = self.validator.validate_and_enrich(
            hybrid_out.normalized_query,
            hybrid_out.candidates,
            document_filter=request.document_filter,
            section_filter=request.section_filter,
            clause_type_filter=request.clause_type_filter,
            effective_date_filter=request.effective_date_filter,
            expand_conflicts=True,
        )

        filters_applied: dict[str, str] = {}
        if request.document_filter:
            filters_applied["document"] = request.document_filter
        if request.section_filter:
            filters_applied["section"] = request.section_filter
        if request.clause_type_filter:
            filters_applied["clause_type"] = request.clause_type_filter
        if request.effective_date_filter:
            filters_applied["effective_date"] = request.effective_date_filter

        metadata = RetrievalMetadata(
            normalized_query=hybrid_out.normalized_query,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            final_top_k=request.top_k,
            rrf_k=self.settings.RRF_K,
            reranking_enabled=self.settings.RERANKING_ENABLED,
            reranking_applied=hybrid_out.reranking_applied,
            reranker_name=hybrid_out.reranker_name,
            dense_candidates_found=hybrid_out.dense_candidates_found,
            bm25_candidates_found=hybrid_out.bm25_candidates_found,
            total_unique_candidates=hybrid_out.total_unique_candidates,
            filters_applied=filters_applied,
            has_any_conflict=any(item.has_unresolved_conflict for item in validated_items),
            has_any_uncertainty=any(item.is_uncertain for item in validated_items),
            missing_section_warnings=missing_warnings,
        )

        return RetrievalSearchResponse(
            query=request.query,
            results=validated_items,
            metadata=metadata,
        )
