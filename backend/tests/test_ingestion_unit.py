"""Unit tests for currency normalization, financial parsing, deduplication safety, and table validation."""

from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from app.ingestion.deduplicator import deduplicate_clauses
from app.ingestion.normalizer import extract_financial_values, normalize_currency_text
from app.ingestion.parser import _validate_and_build_tables
from app.ingestion.pdf_extractor import (
    DocumentExtractionBundle,
    RawTableCandidate,
    extract_pdf_document,
)
from app.models.ingestion import ExtractedSection, PolicyClause, SourceDocument


def test_currency_normalization_handles_unambiguous_prefixes_and_preserves_ids() -> None:
    """Context-aware normalization converts INR 'I'/'n' prefixes without touching Roman numerals or IDs."""
    sample = (
        "Under Section I and Tier II rules, minimum deposit is I1,000 and maximum limit is I50,00,000. "
        "Late fee is n500 per bounce under ISO 27001 and PCI-DSS V4.0, Section 1. "
        "I confirm that I am eligible."
    )
    res = normalize_currency_text(sample)

    assert "₹1,000" in res.normalized_text
    assert "₹50,00,000" in res.normalized_text
    assert "₹500" in res.normalized_text
    assert "Section I" in res.normalized_text
    assert "Tier II" in res.normalized_text
    assert "ISO 27001" in res.normalized_text
    assert "PCI-DSS V4.0" in res.normalized_text
    assert "Section 1" in res.normalized_text
    assert "I confirm that I am eligible." in res.normalized_text
    assert res.corrupted_numeric_tokens == []


def test_corrupted_numerical_values_are_detected_and_never_guessed() -> None:
    """Malformed numerals like I5,00,0 and I1,00,0 are flagged uncertain with amount=None and provenance."""
    text = "Contactless Tap daily limit: I5,00,0 and Loan Cancellation / Reversal Fee: I1,00,0 + GST."
    norm_res = normalize_currency_text(text)
    fin_vals = extract_financial_values(
        text,
        norm_res.normalized_text,
        source_document_id="DOC-TEST",
        page_number=9,
        applicability="Test Table",
    )

    assert set(norm_res.corrupted_numeric_tokens) == {"I5,00,0", "I1,00,0"}
    assert "I5,00,0" in norm_res.normalized_text
    assert "I1,00,0" in norm_res.normalized_text

    uncertain = [fv for fv in fin_vals if fv.is_uncertain]
    assert len(uncertain) == 2
    assert all(fv.amount is None for fv in uncertain)
    assert all(fv.source_document_id == "DOC-TEST" and fv.page_number == 9 for fv in uncertain)
    assert all(fv.normalization_reason for fv in uncertain)
    assert {fv.original_text for fv in uncertain} == {"I5,00,0", "I1,00,0"}


def test_financial_extraction_preserves_ranges_rates_and_sla_units() -> None:
    """Extractor separates currency bounds, APR/monthly rates, and T+N SLA day types."""
    text = (
        "Mandate fee I150 - I350. Interest 3.49% per month (41.88% p.a.) "
        "plus 18% GST. Auto-reversal within T+2 business days vs T+5 calendar days."
    )
    values = extract_financial_values(
        text, source_document_id="DOC-TEST", page_number=2, applicability="Fees"
    )

    ranges = [v for v in values if v.lower_bound is not None]
    assert len(ranges) == 1
    assert ranges[0].lower_bound == "150"
    assert ranges[0].upper_bound == "350"
    assert ranges[0].min_inclusive is True
    assert ranges[0].max_inclusive is True
    assert ranges[0].source_document_id == "DOC-TEST"
    assert ranges[0].page_number == 2

    units = {v.unit for v in values}
    assert "percent_per_month" in units
    assert "percent_per_annum" in units
    assert "percent_gst" in units
    assert "tat_business_days" in units
    assert "tat_calendar_days" in units


def test_deduplication_never_merges_different_numbers_or_effective_dates() -> None:
    """Clauses differing in numeric values or effective dates must remain distinct."""
    base_kwargs = {
        "source_document_id": "DOC-TEST",
        "original_filename": "test.pdf",
        "document_code": "DOC-TEST",
        "document_title": "Test",
        "page_start": 1,
        "page_end": 1,
        "section_number": "1",
        "section_title": "Fees",
        "clause_type": "fee_row",
        "topic": "Fee",
        "extraction_method": "unit_test",
    }
    c1 = PolicyClause(
        clause_record_id="CL-1",
        clause_id="TEST-001",
        effective_date="October 1, 2026",
        raw_text="Mandate Registration fee is I150 - I400.",
        normalized_text="Mandate Registration fee is ₹150 - ₹400.",
        raw_sha256="a1",
        normalized_sha256="b1",
        **base_kwargs,
    )
    c2 = PolicyClause(
        clause_record_id="CL-2",
        clause_id="TEST-002",
        effective_date="October 1, 2026",
        raw_text="Mandate Registration fee is I150 - I350.",
        normalized_text="Mandate Registration fee is ₹150 - ₹350.",
        raw_sha256="a2",
        normalized_sha256="b2",
        **base_kwargs,
    )
    c3 = PolicyClause(
        clause_record_id="CL-3",
        clause_id="TEST-003",
        effective_date="November 1, 2026",
        raw_text="Mandate Registration fee is I150 - I400.",
        normalized_text="Mandate Registration fee is ₹150 - ₹400.",
        raw_sha256="a1",
        normalized_sha256="b1",
        **base_kwargs,
    )
    c4 = PolicyClause(
        clause_record_id="CL-4",
        clause_id="TEST-004",
        effective_date="October 1, 2026",
        raw_text="Mandate Registration fee is I150 - I400.",
        normalized_text="Mandate Registration fee is ₹150 - ₹400.",
        raw_sha256="a1",
        normalized_sha256="b1",
        **base_kwargs,
    )

    deduped, records = deduplicate_clauses([c1, c2, c3, c4])
    assert deduped[0].duplicate_status == "canonical"
    assert deduped[1].duplicate_status == "unique"
    assert deduped[2].duplicate_status == "unique"
    assert deduped[3].duplicate_status == "exact_duplicate"
    assert deduped[3].canonical_id == "CL-1"
    assert len(records) == 1


def test_table_validation_flags_continuations_cross_section_splits_and_broken_columns() -> None:
    """Validator separates true continuations from headerless new-section tables and broken grids."""
    doc = SourceDocument(
        source_document_id="DOC-TBL",
        original_filename="tbl.pdf",
        file_path="tbl.pdf",
        file_sha256="0" * 64,
        file_size_bytes=100,
        extraction_status="success",
        extraction_timestamp=datetime.now(tz=timezone.utc),
        pipeline_version="0.2.0",
    )
    sec4 = ExtractedSection(
        section_id="SEC-4",
        source_document_id="DOC-TBL",
        original_filename="tbl.pdf",
        page_start=1,
        page_end=2,
        section_number="4",
        section_title="Standards 4",
        raw_text="Section 4: Standards 4",
        normalized_text="Section 4: Standards 4",
        raw_sha256="x",
        normalized_sha256="x",
        extraction_method="test",
    )
    sec5 = ExtractedSection(
        section_id="SEC-5",
        source_document_id="DOC-TBL",
        original_filename="tbl.pdf",
        page_start=1,
        page_end=2,
        section_number="5",
        section_title="Standards 5",
        raw_text="Section 5: Standards 5",
        normalized_text="Section 5: Standards 5",
        raw_sha256="y",
        normalized_sha256="y",
        extraction_method="test",
    )
    t1 = RawTableCandidate(
        page_number=1,
        bbox=(36.0, 200.0, 500.0, 300.0),
        raw_rows=[["Rule ID", "Fee"], ["SAV-OPS-401", "I50"]],
        raw_table_text="Rule ID | Fee\nSAV-OPS-401 | I50",
        extraction_method="pymupdf_find_tables",
    )
    t2 = RawTableCandidate(
        page_number=2,
        bbox=(36.0, 42.0, 500.0, 90.0),
        raw_rows=[["SAV-OPS-501", "I0"]],
        raw_table_text="SAV-OPS-501 | I0",
        extraction_method="pymupdf_find_tables",
    )
    t3 = RawTableCandidate(
        page_number=2,
        bbox=(36.0, 300.0, 500.0, 360.0),
        raw_rows=[["Col1", "Col2"], ["OnlyOneCell"]],
        raw_table_text="Col1 | Col2\nOnlyOneCell",
        extraction_method="pymupdf_find_tables",
    )

    bundle = DocumentExtractionBundle(
        source_document=doc, pages=[], line_spans=[], raw_tables=[t1, t2, t3]
    )
    validated = _validate_and_build_tables(
        bundle, [sec4, sec5], {"SEC-4": (1, 100.0), "SEC-5": (1, 400.0)}
    )

    assert validated[0].validation_status == "verified"
    assert validated[0].normalized_structured_rows == [{"Rule ID": "SAV-OPS-401", "Fee": "₹50"}]

    # t2 belongs to section 5 (SAV-OPS-501), so it must NOT be linked as a continuation of section 4
    assert validated[1].section_number == "5"
    assert validated[1].is_continuation is False
    assert validated[1].continuation_of_table_id is None
    assert validated[1].validation_status == "uncertain"
    assert validated[1].headers == []
    assert validated[1].inferred_headers == ["Rule ID", "Fee"]
    assert validated[1].normalized_structured_rows == [{"Rule ID": "SAV-OPS-501", "Fee": "₹0"}]

    assert validated[2].validation_status == "failed"


def test_unreadable_corrupted_pdf_is_reported_not_silently_skipped(tmp_path: Path) -> None:
    """Corrupted non-PDF bytes fail explicitly with extraction_status='failed' and warning."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT A REAL PDF FILE")

    bundle = extract_pdf_document(bad_pdf)
    assert bundle.source_document.extraction_status == "failed"
    assert bundle.source_document.page_count == 0
    assert bundle.source_document.extraction_warnings


def test_empty_pdf_page_triggers_low_text_and_manual_inspection_flag(tmp_path: Path) -> None:
    """A valid PDF containing a blank page triggers low-text page warnings."""
    empty_pdf = tmp_path / "blank_page.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(empty_pdf)
    doc.close()

    bundle = extract_pdf_document(empty_pdf)
    assert bundle.source_document.page_count == 1
    assert len(bundle.pages) == 1
    assert bundle.pages[0].is_low_text is True
    assert bundle.pages[0].needs_manual_inspection is True
    assert bundle.pages[0].quality_status == "uncertain"
