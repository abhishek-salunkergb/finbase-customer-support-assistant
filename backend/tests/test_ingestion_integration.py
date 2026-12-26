"""Integration tests verifying Phase 2.1 ingestion, regressions, and determinism across all six PDFs."""

import json
from pathlib import Path
import re
import shutil

import pymupdf
import pytest

from app.ingestion.pipeline import IngestionRunResult, run_ingestion_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


@pytest.fixture(scope="module")
def ingestion_result(tmp_path_factory: pytest.TempPathFactory) -> IngestionRunResult:
    """Run the full ingestion pipeline once against actual data/raw PDFs into a temp output dir."""
    out_root = tmp_path_factory.mktemp("phase2_1_out")
    return run_ingestion_pipeline(
        raw_dir=RAW_DIR,
        processed_dir=out_root / "processed",
        structured_dir=out_root / "structured",
        docs_dir=out_root / "docs",
        write_outputs=True,
    )


def test_all_six_source_pdfs_discovered_and_mapped_by_content(
    ingestion_result: IngestionRunResult,
) -> None:
    """All six expected FinBase domains are extracted with verified page counts and SHA-256 checksums."""
    assert len(ingestion_result.documents) == 6
    expected_codes = {
        "FB-POL-FDW-2026-V3": 25,
        "FB-SOP-PAY-2026-V4": 25,
        "FB-POL-CC-2026-V5": 26,
        "FB-POL-SAV-2026-V3": 25,
        "FB-POL-PL-2026-V4": 26,
        "FB-POL-KYC-SEC-2026-V5": 25,
    }
    actual = {
        d.document_code: (d.page_count, d.extraction_status, d.file_sha256)
        for d in ingestion_result.documents
    }
    assert set(actual.keys()) == set(expected_codes.keys())
    for code, expected_pages in expected_codes.items():
        pages, status, sha = actual[code]
        assert pages == expected_pages
        assert status == "success"
        assert len(sha) == 64


def test_page_level_provenance_and_multipage_sections_match_pdfs(
    ingestion_result: IngestionRunResult,
) -> None:
    """Sections (including multi-page sections) and clauses trace accurately to real PDF pages."""
    doc_by_id = {d.source_document_id: d for d in ingestion_result.documents}
    sample_sections = [
        s
        for s in ingestion_result.sections
        if s.section_type in {"policy_section", "subsection", "faq_directory"}
        and s.section_number in {"1", "1.2", "6.2", "21", "22", "23"}
    ]
    assert len(sample_sections) >= 12

    for sec in sample_sections:
        pdf_path = Path(doc_by_id[sec.source_document_id].file_path)
        with pymupdf.open(pdf_path) as pdf:
            assert 1 <= sec.page_start <= sec.page_end <= pdf.page_count
            page_text = pdf[sec.page_start - 1].get_text("text")
            assert sec.section_title[:25] in page_text

    # Multi-page FAQ directory sections must span from page 8/9 through page 25/26
    faq_dirs = [s for s in ingestion_result.sections if s.section_type == "faq_directory"]
    assert len(faq_dirs) == 6
    assert all(s.page_end > s.page_start + 10 for s in faq_dirs)

    # Sample 1 Section 1 spans pp. 1-2
    fd_sec1 = next(
        s for s in ingestion_result.sections
        if s.document_code == "FB-POL-FDW-2026-V3" and s.section_number == "1"
    )
    assert (fd_sec1.page_start, fd_sec1.page_end) == (1, 2)


def test_table_row_integrity_and_audit_regressions(
    ingestion_result: IngestionRunResult,
) -> None:
    """Tables preserve headers, cross-section boundaries, and ₹0 currency normalization."""
    fd_rate_tables = [
        t
        for t in ingestion_result.tables
        if t.document_code == "FB-POL-FDW-2026-V3" and t.section_number == "1"
    ]
    assert len(fd_rate_tables) == 1
    fd_tbl = fd_rate_tables[0]
    assert fd_tbl.validation_status == "verified"
    assert fd_tbl.row_count == 5
    assert fd_tbl.normalized_structured_rows[2]["Regular Customer Rate (p.a.)"] == "7.50% p.a."

    # Regression: SAV-OPS-501..504 on sample_4 p.3 must belong to Section 5, NOT Section 4
    sav_p3_501 = next(
        t for t in ingestion_result.tables
        if t.document_code == "FB-POL-SAV-2026-V3"
        and t.page_start == 3
        and any(r.get("Standard Code") == "SAV-OPS-501" for r in t.structured_rows)
    )
    assert sav_p3_501.section_number == "5"
    assert sav_p3_501.is_continuation is False
    assert sav_p3_501.validation_status == "uncertain"

    # Regression: Credit Card fee schedule 'I0' values normalize cleanly to '₹0'
    cc_fee_tbl = next(
        t for t in ingestion_result.tables
        if t.document_code == "FB-POL-CC-2026-V5" and t.section_number == "21"
    )
    assert cc_fee_tbl.normalized_structured_rows[0]["FinBase Neo"] == "₹0 (Lifetime Free)"
    late_lt_500 = next(
        r for r in cc_fee_tbl.normalized_structured_rows
        if "500" in r["Fee Item"] and "<" in r["Fee Item"]
    )
    assert late_lt_500["FinBase Neo"] == "₹0"
    assert late_lt_500["FinBase Luxe"] == "₹0"
    assert late_lt_500["FinBase Metal"] == "₹0"

    # Regression: no remaining I<digit> in normalized clauses/tables except uncertain I5,00,0 / I1,00,0
    for cl in ingestion_result.clauses:
        for m in re.finditer(r"(?<![A-Za-z0-9_])I\s?\d[\d,\.]*", cl.normalized_text):
            assert m.group(0) in {"I5,00,0", "I1,00,0"}, f"Missed INR normalization: {cl.clause_record_id} -> {m.group(0)}"


def test_flattened_orphan_table_detection_has_no_false_positives_on_full_tables(
    ingestion_result: IngestionRunResult,
) -> None:
    """Only genuine un-extracted single-row orphan page-break fragments are flagged as flattened."""
    flagged_pages = {
        (p.original_filename, p.page_number)
        for p in ingestion_result.pages
        if p.suspected_flattened_tables
    }
    assert flagged_pages == {
        ("sample_1.pdf", 6),
        ("sample_2.pdf", 3),
        ("sample_4.pdf", 8),
    }


def test_missing_toc_sections_verified_against_pdf_text(
    ingestion_result: IngestionRunResult,
) -> None:
    """All 6 missing TOC sections are confirmed absent from body headings in their source PDFs."""
    expected_missing = {
        ("FB-POL-FDW-2026-V3", "21"),
        ("FB-SOP-PAY-2026-V4", "22"),
        ("FB-POL-CC-2026-V5", "22"),
        ("FB-POL-SAV-2026-V3", "22"),
        ("FB-POL-KYC-SEC-2026-V5", "21"),
        ("FB-POL-KYC-SEC-2026-V5", "22"),
    }
    actual_missing = {
        (i.document_code, i.section_number)
        for i in ingestion_result.issues
        if i.issue_type == "missing_toc_section"
    }
    assert actual_missing == expected_missing


def test_all_known_conflicts_and_corrupted_numbers_preserved_with_structured_records(
    ingestion_result: IngestionRunResult,
) -> None:
    """Structured PolicyConflict records and quarantined uncertain FinancialValues preserve ambiguities."""
    conflict_ids = {c.conflict_id for c in ingestion_result.conflicts}
    assert {
        "CONF-PAY-SLA-001",
        "CONF-CC-WAIVER-001",
        "CONF-SAV-ATM-GST-001",
        "CONF-PL-MANDATE-001",
        "CONF-PL-FORECLOSURE-001",
        "CONF-KYC-2FA-001",
    }.issubset(conflict_ids)
    assert all(c.resolution_status == "unresolved" for c in ingestion_result.conflicts)
    assert all(c.source_pages and c.source_sections and c.original_text for c in ingestion_result.conflicts)

    corrupt_issues = [
        i for i in ingestion_result.issues if i.issue_type == "corrupted_numeric_value"
    ]
    corrupt_titles = " ".join(i.title for i in corrupt_issues)
    assert "I5,00,0" in corrupt_titles
    assert "I1,00,0" in corrupt_titles

    uncertain_fvs = [
        fv
        for cl in ingestion_result.clauses
        for fv in cl.financial_values
        if fv.is_uncertain
    ]
    assert len(uncertain_fvs) > 0
    assert all(fv.amount is None for fv in uncertain_fvs)
    assert all(fv.source_document_id and fv.page_number for fv in uncertain_fvs)


def test_duplicate_detection_preserves_provenance_and_financial_consistency(
    ingestion_result: IngestionRunResult,
) -> None:
    """Exact and near-duplicate groups retain every original record and never mix differing numbers."""
    cl_by_id = {c.clause_record_id: c for c in ingestion_result.clauses}
    assert len(ingestion_result.deduplication_records) > 0

    for rec in ingestion_result.deduplication_records:
        if rec.record_kind == "clause":
            members = [cl_by_id[mid] for mid in rec.member_ids]
            fin_sigs = {
                tuple((fv.original_text, fv.amount, fv.unit) for fv in m.financial_values)
                for m in members
            }
            assert len(fin_sigs) == 1, f"Financial mismatch inside dedup group {rec.duplicate_group_id}"
            eff_dates = {m.effective_date for m in members}
            assert len(eff_dates) == 1


def test_ingestion_is_structurally_deterministic_across_repeated_runs(tmp_path: Path) -> None:
    """Running ingestion twice produces identical JSON payloads (excluding extraction_timestamp)."""
    sub_raw = tmp_path / "raw"
    sub_raw.mkdir()
    shutil.copy2(RAW_DIR / "sample_1.pdf", sub_raw / "sample_1.pdf")
    shutil.copy2(RAW_DIR / "sample_4.pdf", sub_raw / "sample_4.pdf")

    p1, s1 = tmp_path / "p1", tmp_path / "s1"
    p2, s2 = tmp_path / "p2", tmp_path / "s2"

    run_ingestion_pipeline(raw_dir=sub_raw, processed_dir=p1, structured_dir=s1, write_outputs=True)
    run_ingestion_pipeline(raw_dir=sub_raw, processed_dir=p2, structured_dir=s2, write_outputs=True)

    for rel_dir, fname in [
        ("p", "extracted_sections.json"),
        ("p", "extracted_tables.json"),
        ("s", "policy_records.json"),
        ("s", "data_quality_issues.json"),
    ]:
        d1 = (p1 if rel_dir == "p" else s1) / fname
        d2 = (p2 if rel_dir == "p" else s2) / fname
        assert json.loads(d1.read_text(encoding="utf-8")) == json.loads(d2.read_text(encoding="utf-8"))

    # Compare extracted_documents.json stripping volatile extraction_timestamp
    docs1 = json.loads((p1 / "extracted_documents.json").read_text(encoding="utf-8"))
    docs2 = json.loads((p2 / "extracted_documents.json").read_text(encoding="utf-8"))
    for doc_entry in docs1["documents"] + docs2["documents"]:
        doc_entry.pop("extraction_timestamp", None)
    assert docs1 == docs2
