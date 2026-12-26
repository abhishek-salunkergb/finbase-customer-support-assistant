"""SQLAlchemy 2.x ORM models for the FinBase SQLite structured policy knowledge base."""

from sqlalchemy import (
    Boolean,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all SQLite policy tables."""


class DocumentORM(Base):
    """Persisted source document metadata and provenance."""

    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_code: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    document_title: Mapped[str] = mapped_column(String(512), default="")
    expected_domain: Mapped[str | None] = mapped_column(String(256), nullable=True)
    effective_date: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    issuing_authority: Mapped[str | None] = mapped_column(String(512), nullable=True)
    classification: Mapped[str | None] = mapped_column(String(256), nullable=True)
    source_filename: Mapped[str] = mapped_column(String(256), index=True)
    total_pages: Mapped[int] = mapped_column(Integer)
    document_hash: Mapped[str] = mapped_column(String(64), index=True)
    extraction_status: Mapped[str] = mapped_column(String(32))
    ingestion_version: Mapped[str] = mapped_column(String(32))
    toc_entries_json: Mapped[str] = mapped_column(Text, default="[]")

    clauses: Mapped[list["PolicyClauseORM"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class PolicyClauseORM(Base):
    """Persisted policy clause with original/normalized text, provenance, and dedup linkage."""

    __tablename__ = "policy_clauses"

    clause_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("documents.document_id", ondelete="CASCADE"), index=True
    )
    source_clause_ref: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    section_number: Mapped[str] = mapped_column(String(64), index=True)
    section_title: Mapped[str] = mapped_column(String(512))
    clause_type: Mapped[str] = mapped_column(String(64), index=True)
    topic: Mapped[str] = mapped_column(String(512), default="")
    original_text: Mapped[str] = mapped_column(Text)
    normalized_text: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int] = mapped_column(Integer, index=True)
    page_end: Mapped[int] = mapped_column(Integer)
    effective_date: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    quality_status: Mapped[str] = mapped_column(String(32), index=True)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    uncertainty_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    duplicate_status: Mapped[str] = mapped_column(String(32), index=True)
    canonical_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    duplicate_group_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    conflict_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    extraction_method: Mapped[str] = mapped_column(String(128))
    raw_sha256: Mapped[str] = mapped_column(String(64))
    normalized_sha256: Mapped[str] = mapped_column(String(64))

    document: Mapped[DocumentORM] = relationship(back_populates="clauses")
    financial_values: Mapped[list["FinancialValueORM"]] = relationship(
        back_populates="clause", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_clauses_doc_sec_type", "document_id", "section_number", "clause_type"),
        Index("ix_clauses_dup_status", "duplicate_status", "document_id"),
    )


class FinancialValueORM(Base):
    """Persisted extracted financial amount, range, percentage, or SLA value."""

    __tablename__ = "financial_values"

    financial_value_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    clause_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("policy_clauses.clause_id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[str] = mapped_column(String(128), index=True)
    value_type: Mapped[str] = mapped_column(String(32), index=True)
    original_value: Mapped[str] = mapped_column(String(256))
    normalized_value: Mapped[str | None] = mapped_column(String(256), nullable=True)
    currency: Mapped[str | None] = mapped_column(String(16), nullable=True)
    amount: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lower_bound: Mapped[str | None] = mapped_column(String(64), nullable=True)
    upper_bound: Mapped[str | None] = mapped_column(String(64), nullable=True)
    min_inclusive: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    max_inclusive: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    period: Mapped[str | None] = mapped_column(String(64), nullable=True)
    conditions: Mapped[str | None] = mapped_column(Text, nullable=True)
    applicability: Mapped[str | None] = mapped_column(String(512), nullable=True)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    normalization_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_page: Mapped[int] = mapped_column(Integer)

    clause: Mapped[PolicyClauseORM] = relationship(back_populates="financial_values")


class PolicyConflictORM(Base):
    """Persisted unresolved policy conflict record with cross-referenced clauses and pages."""

    __tablename__ = "policy_conflicts"

    conflict_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("documents.document_id", ondelete="CASCADE"), index=True
    )
    conflicting_clause_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    conflicting_values_json: Mapped[str] = mapped_column(Text, default="[]")
    source_sections_json: Mapped[str] = mapped_column(Text, default="[]")
    source_pages_json: Mapped[str] = mapped_column(Text, default="[]")
    original_text_json: Mapped[str] = mapped_column(Text, default="[]")
    conflict_description: Mapped[str] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(32), index=True)
    resolution_status: Mapped[str] = mapped_column(String(32), index=True)


class DataQualityIssueORM(Base):
    """Persisted data-quality issue record (missing sections, corrupted numbers, warnings)."""

    __tablename__ = "data_quality_issues"

    issue_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    document_id: Mapped[str | None] = mapped_column(
        String(128), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=True, index=True
    )
    clause_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    issue_type: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(32), index=True)
    source_pages_json: Mapped[str] = mapped_column(Text, default="[]")
    section_number: Mapped[str | None] = mapped_column(String(64), nullable=True)
    section_title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    title: Mapped[str] = mapped_column(String(512))
    description: Mapped[str] = mapped_column(Text)
    raw_evidence_json: Mapped[str] = mapped_column(Text, default="[]")
    is_resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    resolution_policy: Mapped[str] = mapped_column(Text)
