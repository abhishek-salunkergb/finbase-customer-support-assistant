"""Pydantic v2 schemas for policy-aware hybrid retrieval requests and responses."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .knowledge import FinancialValueRecord, PolicyConflictRecord


class RetrievalSearchRequest(BaseModel):
    """Request payload for POST /api/v1/retrieval/search."""

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    dense_top_k: int | None = Field(default=None, ge=1, le=100)
    bm25_top_k: int | None = Field(default=None, ge=1, le=100)
    document_filter: str | None = None
    section_filter: str | None = None
    clause_type_filter: str | None = None
    effective_date_filter: str | None = None

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace-only.")
        return cleaned


class MissingSectionWarning(BaseModel):
    """Explicit warning when a query touches a missing TOC section."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    document_code: str
    section_number: str
    section_title: str
    reason: str


class RetrievedEvidenceItem(BaseModel):
    """Single policy-validated evidence item returned by Hybrid RRF retrieval."""

    model_config = ConfigDict(frozen=True)

    clause_id: str
    document_id: str
    document_code: str
    document_title: str
    source_filename: str
    section_number: str
    section_title: str
    clause_type: str
    page_number: int
    effective_date: str | None = None
    original_text: str
    normalized_text: str
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float
    rerank_score: float | None = None
    retrieval_methods: list[
        Literal["dense", "bm25", "conflict_expansion", "quarantined_lookup", "section_expansion"]
    ]
    quality_status: str
    is_uncertain: bool
    uncertainty_reasons: list[str] = Field(default_factory=list)
    has_unresolved_conflict: bool = False
    conflict_ids: list[str] = Field(default_factory=list)
    conflicts: list[PolicyConflictRecord] = Field(default_factory=list)
    financial_values: list[FinancialValueRecord] = Field(default_factory=list)


class RetrievalMetadata(BaseModel):
    """Diagnostics describing how retrieval, fusion, reranking, and validation ran."""

    model_config = ConfigDict(frozen=True)

    normalized_query: str
    dense_top_k: int
    bm25_top_k: int
    final_top_k: int
    rrf_k: int
    reranking_enabled: bool
    reranking_applied: bool
    reranker_name: str | None = None
    dense_candidates_found: int
    bm25_candidates_found: int
    total_unique_candidates: int
    filters_applied: dict[str, str]
    has_any_conflict: bool
    has_any_uncertainty: bool
    missing_section_warnings: list[MissingSectionWarning] = Field(default_factory=list)


class RetrievalSearchResponse(BaseModel):
    """Response payload for POST /api/v1/retrieval/search."""

    model_config = ConfigDict(frozen=True)

    query: str
    results: list[RetrievedEvidenceItem]
    metadata: RetrievalMetadata
