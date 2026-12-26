"""End-to-end deterministic Phase 2 PDF ingestion and data-quality pipeline."""

from dataclasses import dataclass
import json
from pathlib import Path

from ..core.logging import get_logger
from ..models.ingestion import (
    DataQualityIssue,
    DeduplicationRecord,
    ExtractedPage,
    ExtractedSection,
    ExtractedTable,
    PolicyClause,
    PolicyConflict,
    SourceDocument,
)
from .auditor import run_data_quality_audit
from .constants import PIPELINE_VERSION
from .deduplicator import deduplicate_clauses, deduplicate_sections
from .parser import parse_document_bundle
from .pdf_extractor import discover_pdf_files, extract_pdf_document
from .report_generator import generate_data_quality_report_md, generate_ingestion_report_md

logger = get_logger(__name__)


@dataclass
class IngestionRunResult:
    """In-memory and persisted summary of an ingestion pipeline execution."""

    documents: list[SourceDocument]
    pages: list[ExtractedPage]
    sections: list[ExtractedSection]
    tables: list[ExtractedTable]
    clauses: list[PolicyClause]
    deduplication_records: list[DeduplicationRecord]
    issues: list[DataQualityIssue]
    conflicts: list[PolicyConflict]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_ingestion_pipeline(
    *,
    raw_dir: Path,
    processed_dir: Path,
    structured_dir: Path,
    docs_dir: Path | None = None,
    write_outputs: bool = True,
) -> IngestionRunResult:
    """Execute deterministic extraction, parsing, deduplication, audit, and artifact persistence."""
    pdf_files = discover_pdf_files(raw_dir)
    logger.info(
        "Starting Phase 2 ingestion pipeline",
        extra={"raw_dir": str(raw_dir), "pdf_count": len(pdf_files), "pipeline_version": PIPELINE_VERSION},
    )

    documents: list[SourceDocument] = []
    all_pages: list[ExtractedPage] = []
    all_sections: list[ExtractedSection] = []
    all_tables: list[ExtractedTable] = []
    all_clauses: list[PolicyClause] = []

    for pdf_path in pdf_files:
        bundle = extract_pdf_document(pdf_path)
        documents.append(bundle.source_document)
        all_pages.extend(bundle.pages)

        if bundle.source_document.extraction_status != "failed":
            sections, tables, clauses = parse_document_bundle(bundle)
            all_sections.extend(sections)
            all_tables.extend(tables)
            all_clauses.extend(clauses)

    # Deduplicate safely without deleting original records
    all_sections, sec_dedup = deduplicate_sections(all_sections)
    all_clauses, cl_dedup = deduplicate_clauses(all_clauses)
    dedup_records = [*sec_dedup, *cl_dedup]

    # Run programmatic data-quality and conflict audit
    issues, conflicts = run_data_quality_audit(
        documents=documents,
        pages=all_pages,
        sections=all_sections,
        tables=all_tables,
        clauses=all_clauses,
        dedup_records=dedup_records,
    )

    if write_outputs:
        _write_json(
            processed_dir / "extracted_documents.json",
            {
                "pipeline_version": PIPELINE_VERSION,
                "document_count": len(documents),
                "page_count": len(all_pages),
                "documents": [d.model_dump(mode="json") for d in documents],
                "pages": [p.model_dump(mode="json") for p in all_pages],
            },
        )
        _write_json(
            processed_dir / "extracted_sections.json",
            {
                "pipeline_version": PIPELINE_VERSION,
                "section_count": len(all_sections),
                "sections": [s.model_dump(mode="json") for s in all_sections],
            },
        )
        _write_json(
            processed_dir / "extracted_tables.json",
            {
                "pipeline_version": PIPELINE_VERSION,
                "table_count": len(all_tables),
                "tables": [t.model_dump(mode="json") for t in all_tables],
            },
        )

        canonical_or_unique = [
            c for c in all_clauses if c.duplicate_status in {"unique", "canonical"}
        ]
        _write_json(
            structured_dir / "policy_records.json",
            {
                "pipeline_version": PIPELINE_VERSION,
                "total_clause_count": len(all_clauses),
                "canonical_or_unique_count": len(canonical_or_unique),
                "deduplication_group_count": len(dedup_records),
                "policy_conflict_count": len(conflicts),
                "policy_conflicts": [cf.model_dump(mode="json") for cf in conflicts],
                "deduplication_records": [r.model_dump(mode="json") for r in dedup_records],
                "policy_clauses": [c.model_dump(mode="json") for c in all_clauses],
            },
        )
        _write_json(
            structured_dir / "data_quality_issues.json",
            {
                "pipeline_version": PIPELINE_VERSION,
                "issue_count": len(issues),
                "issues": [i.model_dump(mode="json") for i in issues],
            },
        )

        if docs_dir is not None:
            docs_dir.mkdir(parents=True, exist_ok=True)
            (docs_dir / "ingestion_report.md").write_text(
                generate_ingestion_report_md(
                    documents=documents,
                    pages=all_pages,
                    sections=all_sections,
                    tables=all_tables,
                    clauses=all_clauses,
                    dedup_records=dedup_records,
                    issues=issues,
                ),
                encoding="utf-8",
            )
            (docs_dir / "data_quality_report.md").write_text(
                generate_data_quality_report_md(
                    documents=documents,
                    pages=all_pages,
                    sections=all_sections,
                    tables=all_tables,
                    clauses=all_clauses,
                    dedup_records=dedup_records,
                    issues=issues,
                ),
                encoding="utf-8",
            )

    logger.info(
        "Completed Phase 2 ingestion pipeline",
        extra={
            "documents": len(documents),
            "pages": len(all_pages),
            "sections": len(all_sections),
            "tables": len(all_tables),
            "clauses": len(all_clauses),
            "issues": len(issues),
        },
    )

    return IngestionRunResult(
        documents=documents,
        pages=all_pages,
        sections=all_sections,
        tables=all_tables,
        clauses=all_clauses,
        deduplication_records=dedup_records,
        issues=issues,
        conflicts=conflicts,
    )
