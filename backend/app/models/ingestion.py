"""Pydantic v2 data models for PDF ingestion, provenance, and data quality auditing."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

QualityStatus = Literal["verified", "uncertain", "corrupted", "missing", "conflicted"]
TableValidationStatus = Literal["verified", "uncertain", "failed"]
DuplicateStatus = Literal["unique", "canonical", "exact_duplicate", "near_duplicate"]


class FinancialValue(BaseModel):
    """Structured representation of a financial amount, rate, limit, or duration."""

    model_config = ConfigDict(frozen=True)

    original_text: str
    normalized_text: str | None = None
    amount: str | None = None
    currency: str | None = None
    unit: str | None = None
    lower_bound: str | None = None
    upper_bound: str | None = None
    min_inclusive: bool | None = None
    max_inclusive: bool | None = None
    condition: str | None = None
    applicability: str | None = None
    is_uncertain: bool = False
    normalization_reason: str | None = None
    source_document_id: str | None = None
    page_number: int | None = None


class TocEntry(BaseModel):
    """Table of contents entry extracted from a source document."""

    model_config = ConfigDict(frozen=True)

    section_number: str
    section_title: str
    anchor: str | None = None


class SourceDocument(BaseModel):
    """Metadata, identity, and extraction summary for a single source PDF."""

    source_document_id: str
    original_filename: str
    file_path: str
    file_sha256: str
    file_size_bytes: int
    document_code: str | None = None
    document_title: str | None = None
    expected_domain: str | None = None
    effective_date: str | None = None
    issuing_authority: str | None = None
    classification: str | None = None
    page_count: int = 0
    is_encrypted: bool = False
    extraction_status: Literal["success", "partial", "failed"]
    extraction_warnings: list[str] = Field(default_factory=list)
    toc_entries: list[TocEntry] = Field(default_factory=list)
    extraction_timestamp: datetime
    pipeline_version: str


class ExtractedPage(BaseModel):
    """Page-level raw and normalized extraction record with quality diagnostics."""

    page_id: str
    source_document_id: str
    original_filename: str
    page_number: int = Field(ge=1)
    raw_text: str
    normalized_text: str
    char_count: int = Field(ge=0)
    line_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    is_low_text: bool = False
    has_replacement_chars: bool = False
    currency_anomaly_count: int = Field(default=0, ge=0)
    corrupted_numeric_tokens: list[str] = Field(default_factory=list)
    suspected_flattened_tables: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    needs_manual_inspection: bool = False
    extraction_method: str
    quality_status: QualityStatus = "verified"


class ExtractedSection(BaseModel):
    """Structure-aware document section with full source provenance."""

    section_id: str
    source_document_id: str
    original_filename: str
    document_code: str | None = None
    document_title: str | None = None
    effective_date: str | None = None
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_number: str
    section_title: str
    parent_section_number: str | None = None
    clause_id: str | None = None
    section_type: Literal[
        "policy_section",
        "subsection",
        "faq_directory",
        "extended_annexure",
        "toc",
        "document_header",
    ] = "policy_section"
    raw_text: str
    normalized_text: str
    raw_sha256: str
    normalized_sha256: str
    duplicate_status: DuplicateStatus = "unique"
    canonical_id: str | None = None
    duplicate_group_id: str | None = None
    extraction_method: str
    quality_status: QualityStatus = "verified"


class ExtractedTable(BaseModel):
    """Extracted PDF table with preserved headers, cell structure, and validation status."""

    table_id: str
    source_document_id: str
    original_filename: str
    document_code: str | None = None
    document_title: str | None = None
    effective_date: str | None = None
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_number: str | None = None
    section_title: str | None = None
    clause_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    headers: list[str] = Field(default_factory=list)
    inferred_headers: list[str] | None = None
    raw_rows: list[list[str]] = Field(default_factory=list)
    structured_rows: list[dict[str, str]] = Field(default_factory=list)
    normalized_structured_rows: list[dict[str, str]] = Field(default_factory=list)
    raw_table_text: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    has_explicit_headers: bool = True
    is_continuation: bool = False
    continuation_of_table_id: str | None = None
    validation_status: TableValidationStatus
    validation_notes: list[str] = Field(default_factory=list)
    extraction_method: str
    quality_status: QualityStatus = "verified"


class PolicyClause(BaseModel):
    """Atomic policy rule, guideline, FAQ entry, exclusion, or structured table row."""

    clause_record_id: str
    source_document_id: str
    original_filename: str
    document_code: str | None = None
    document_title: str | None = None
    effective_date: str | None = None
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_number: str
    section_title: str
    clause_id: str | None = None
    clause_type: Literal[
        "rule",
        "faq",
        "fee_row",
        "rate_row",
        "limit_row",
        "exclusion",
        "guideline",
        "sla_row",
        "table_row",
    ]
    topic: str
    raw_text: str
    normalized_text: str
    raw_sha256: str
    normalized_sha256: str
    financial_values: list[FinancialValue] = Field(default_factory=list)
    duplicate_status: DuplicateStatus = "unique"
    canonical_id: str | None = None
    duplicate_group_id: str | None = None
    conflict_ids: list[str] = Field(default_factory=list)
    extraction_method: str
    quality_status: QualityStatus = "verified"


class DeduplicationRecord(BaseModel):
    """Audit record documenting a canonical entity and all linked duplicate occurrences."""

    duplicate_group_id: str
    record_kind: Literal["section", "clause"]
    match_type: Literal["exact_duplicate", "near_duplicate"]
    canonical_id: str
    member_ids: list[str]
    member_provenance: list[dict[str, Any]]
    rationale: str


class PolicyConflict(BaseModel):
    """Structured record of an unresolved internal policy conflict or discrepancy."""

    conflict_id: str
    source_document_id: str
    conflicting_values: list[str]
    source_sections: list[str]
    source_pages: list[int]
    original_text: list[str]
    conflict_description: str
    severity: Literal["info", "warning", "high", "critical"]
    resolution_status: Literal["unresolved", "resolved_from_source"] = "unresolved"


class DataQualityIssue(BaseModel):
    """Auditable data-quality defect, missing section, corruption, or policy conflict."""

    issue_id: str
    issue_type: Literal[
        "currency_symbol_corruption",
        "exact_duplicate",
        "near_duplicate",
        "flattened_table",
        "table_validation_warning",
        "missing_toc_section",
        "policy_conflict",
        "corrupted_numeric_value",
        "low_text_page",
        "replacement_character",
        "filename_mismatch",
        "cross_reference_mismatch",
        "unreadable_pdf",
    ]
    severity: Literal["info", "warning", "high", "critical"]
    source_document_id: str | None = None
    original_filename: str | None = None
    document_code: str | None = None
    document_title: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    section_number: str | None = None
    section_title: str | None = None
    clause_id: str | None = None
    title: str
    description: str
    raw_evidence: list[dict[str, Any]] = Field(default_factory=list)
    is_resolved: bool = False
    resolution_policy: str
