"""Pydantic v2 schemas for knowledge base indexing, documents, clauses, and health."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FinancialValueRecord(BaseModel):
    """Structured financial value returned from SQLite policy store."""

    model_config = ConfigDict(frozen=True)

    financial_value_id: str
    clause_id: str
    value_type: str
    original_value: str
    normalized_value: str | None = None
    currency: str | None = None
    amount: str | None = None
    lower_bound: str | None = None
    upper_bound: str | None = None
    min_inclusive: bool | None = None
    max_inclusive: bool | None = None
    unit: str | None = None
    period: str | None = None
    conditions: str | None = None
    applicability: str | None = None
    is_uncertain: bool
    normalization_reason: str | None = None
    source_page: int


class PolicyConflictRecord(BaseModel):
    """Structured unresolved policy conflict record."""

    model_config = ConfigDict(frozen=True)

    conflict_id: str
    document_id: str
    conflicting_clause_ids: list[str]
    conflicting_values: list[str]
    source_sections: list[str]
    source_pages: list[int]
    original_text: list[str]
    conflict_description: str
    severity: str
    resolution_status: str


class DocumentSummary(BaseModel):
    """Indexed document metadata summary."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    document_code: str
    document_title: str
    expected_domain: str | None = None
    effective_date: str | None = None
    issuing_authority: str | None = None
    source_filename: str
    total_pages: int
    document_hash: str
    ingestion_version: str
    total_clauses: int = 0
    canonical_clauses: int = 0
    conflict_count: int = 0
    missing_sections: list[dict[str, str]] = Field(default_factory=list)


class DocumentDetailResponse(BaseModel):
    """Detailed document view including clause and quality statistics."""

    model_config = ConfigDict(frozen=True)

    document: DocumentSummary
    clause_counts_by_type: dict[str, int]
    uncertain_clause_count: int
    conflicts: list[PolicyConflictRecord]


class DocumentListResponse(BaseModel):
    """Response payload for GET /api/v1/knowledge/documents."""

    model_config = ConfigDict(frozen=True)

    count: int
    documents: list[DocumentSummary]


class ClauseDetailResponse(BaseModel):
    """Detailed structured clause view for GET /api/v1/knowledge/clauses/{clause_id}."""

    model_config = ConfigDict(frozen=True)

    clause_id: str
    document_id: str
    document_code: str
    document_title: str
    source_filename: str
    source_clause_ref: str | None = None
    section_number: str
    section_title: str
    clause_type: str
    topic: str
    original_text: str
    normalized_text: str
    page_number: int
    page_end: int
    effective_date: str | None = None
    quality_status: str
    is_uncertain: bool
    uncertainty_reason: str | None = None
    duplicate_status: str
    canonical_id: str | None = None
    duplicate_group_id: str | None = None
    financial_values: list[FinancialValueRecord] = Field(default_factory=list)
    conflicts: list[PolicyConflictRecord] = Field(default_factory=list)
    related_issues: list[dict[str, Any]] = Field(default_factory=list)


class IndexKnowledgeRequest(BaseModel):
    """Optional parameters for POST /api/v1/knowledge/index."""

    rebuild: bool = False


class IndexKnowledgeResponse(BaseModel):
    """Response payload reporting actual indexing execution and consistency verification."""

    model_config = ConfigDict(frozen=True)

    status: Literal["completed"]
    rebuild: bool
    documents_seeded: int
    total_clauses_seeded: int
    canonical_clauses_indexed: int
    financial_values_seeded: int
    conflicts_seeded: int
    quality_issues_seeded: int
    embeddings_generated: int
    embeddings_reused: int
    qdrant_points_count: int
    bm25_documents_count: int
    embedding_model: str
    embedding_dimension: int
    consistency_verified: bool


class KnowledgeHealthResponse(BaseModel):
    """Response payload for GET /api/v1/knowledge/health."""

    model_config = ConfigDict(frozen=True)

    sqlite_status: Literal["ok", "not_initialized", "error"]
    sqlite_details: dict[str, Any]
    qdrant_status: Literal["ok", "not_initialized", "error"]
    qdrant_mode: str
    collection_name: str
    embedding_model: str
    embedding_model_loaded: bool
    embedding_dimensions: int
    bm25_status: Literal["ok", "not_initialized", "error"]
    bm25_documents_count: int
    indexed_clause_count: int
    indexing_status: Literal["idle", "running"]
