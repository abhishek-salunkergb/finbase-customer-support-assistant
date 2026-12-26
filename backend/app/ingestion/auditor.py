"""Programmatic data quality auditing, conflict detection, and missing-section analysis."""

from collections import defaultdict
import re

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
from .constants import EXPECTED_DOCUMENTS


def _mark_clauses_conflicted(clauses: list[PolicyClause], issue_id: str) -> None:
    for cl in clauses:
        if issue_id not in cl.conflict_ids:
            cl.conflict_ids.append(issue_id)
        if cl.quality_status == "verified":
            cl.quality_status = "conflicted"


def _audit_document_completeness(
    documents: list[SourceDocument],
    issues: list[DataQualityIssue],
) -> None:
    found_domains = {doc.expected_domain for doc in documents if doc.expected_domain}
    domain_to_spec = {spec.domain_name: spec for spec in EXPECTED_DOCUMENTS}

    for doc in documents:
        if doc.extraction_status == "failed":
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-UNREADABLE-{doc.source_document_id}",
                    issue_type="unreadable_pdf",
                    severity="critical",
                    source_document_id=doc.source_document_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    title=f"Unreadable or encrypted PDF: {doc.original_filename}",
                    description="; ".join(doc.extraction_warnings) or "Extraction failed.",
                    resolution_policy="Blocked from ingestion; manual remediation required.",
                )
            )
            continue

        spec = domain_to_spec.get(doc.expected_domain or "")
        if spec and doc.original_filename != spec.expected_legacy_filename:
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-FNAME-{doc.source_document_id}",
                    issue_type="filename_mismatch",
                    severity="info",
                    source_document_id=doc.source_document_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    page_numbers=[1],
                    title=f"Filename differs from legacy naming convention ({doc.original_filename})",
                    description=(
                        f"Discovered '{doc.original_filename}' instead of expected '{spec.expected_legacy_filename}'. "
                        f"Document identity mapped deterministically from title '{doc.document_title}' and code '{doc.document_code}'."
                    ),
                    resolution_policy="Resolved via content-based title/code identity mapping.",
                )
            )

    for spec in EXPECTED_DOCUMENTS:
        if spec.domain_name not in found_domains:
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-MISSING-DOC-{spec.domain_key.upper()}",
                    issue_type="unreadable_pdf",
                    severity="critical",
                    title=f"Expected FinBase document missing: {spec.domain_name}",
                    description=(
                        f"No readable PDF in data/raw/ matched domain '{spec.domain_name}' "
                        f"(expected code prefix {spec.code_prefixes})."
                    ),
                    resolution_policy="Supply missing source PDF before proceeding to indexing.",
                )
            )


def _audit_missing_toc_sections(
    documents: list[SourceDocument],
    sections: list[ExtractedSection],
    issues: list[DataQualityIssue],
) -> None:
    sections_by_doc: dict[str, set[str]] = defaultdict(set)
    for sec in sections:
        sections_by_doc[sec.source_document_id].add(sec.section_number)

    for doc in documents:
        present_nums = sections_by_doc.get(doc.source_document_id, set())
        for toc in doc.toc_entries:
            if toc.section_number not in present_nums:
                issues.append(
                    DataQualityIssue(
                        issue_id=f"ISS-MISSING-SEC-{doc.source_document_id}-{toc.section_number}",
                        issue_type="missing_toc_section",
                        severity="high",
                        source_document_id=doc.source_document_id,
                        original_filename=doc.original_filename,
                        document_code=doc.document_code,
                        document_title=doc.document_title,
                        page_numbers=[1],
                        section_number=toc.section_number,
                        section_title=toc.section_title,
                        title=(
                            f"Missing TOC section {toc.section_number}: {toc.section_title}"
                        ),
                        description=(
                            f"Table of Contents on page 1 lists Section {toc.section_number} "
                            f"('{toc.section_title}'), but no corresponding section heading or body text "
                            "appears in the document."
                        ),
                        raw_evidence=[
                            {
                                "toc_section_number": toc.section_number,
                                "toc_section_title": toc.section_title,
                                "toc_page": 1,
                            }
                        ],
                        resolution_policy=(
                            "Do not fabricate missing section content; trigger abstention when user queries require this section."
                        ),
                    )
                )


def _audit_pages_and_currency(
    documents: list[SourceDocument],
    pages: list[ExtractedPage],
    issues: list[DataQualityIssue],
) -> None:
    doc_map = {d.source_document_id: d for d in documents}
    pages_by_doc: dict[str, list[ExtractedPage]] = defaultdict(list)
    for pg in pages:
        pages_by_doc[pg.source_document_id].append(pg)

    for doc_id, doc_pages in pages_by_doc.items():
        doc = doc_map[doc_id]
        currency_pages = [p.page_number for p in doc_pages if p.currency_anomaly_count > 0]
        total_currency_hits = sum(p.currency_anomaly_count for p in doc_pages)
        if currency_pages:
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-CURR-{doc_id}",
                    issue_type="currency_symbol_corruption",
                    severity="warning",
                    source_document_id=doc_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    page_numbers=currency_pages,
                    title=f"Corrupted Rupee glyph extracted as 'I' across {len(currency_pages)} pages",
                    description=(
                        f"PyMuPDF extracted the INR currency symbol as prefix 'I' ({total_currency_hits} occurrences "
                        f"across pages {currency_pages[0]}-{currency_pages[-1]}). Unambiguous currency amounts were "
                        "normalized to '₹' in normalized_text while preserving raw_text untouched."
                    ),
                    resolution_policy=(
                        "Context-aware normalization applied only where unambiguous; raw_text preserved verbatim."
                    ),
                )
            )

        low_pages = [p.page_number for p in doc_pages if p.is_low_text]
        if low_pages:
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-LOWTEXT-{doc_id}",
                    issue_type="low_text_page",
                    severity="warning",
                    source_document_id=doc_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    page_numbers=low_pages,
                    title=f"Low-text page(s) detected in {doc.original_filename}",
                    description=f"Pages {low_pages} extracted fewer characters than expected threshold.",
                    resolution_policy="Flagged for manual visual inspection.",
                )
            )

        repl_pages = [p.page_number for p in doc_pages if p.has_replacement_chars]
        if repl_pages:
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-REPL-{doc_id}",
                    issue_type="replacement_character",
                    severity="high",
                    source_document_id=doc_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    page_numbers=repl_pages,
                    title=f"Unicode replacement characters (U+FFFD) detected in {doc.original_filename}",
                    description=f"Pages {repl_pages} contain replacement characters indicating encoding loss.",
                    resolution_policy="Flagged for manual verification; do not guess missing glyphs.",
                )
            )

        for pg in doc_pages:
            if pg.suspected_flattened_tables:
                issues.append(
                    DataQualityIssue(
                        issue_id=f"ISS-FLAT-TBL-{doc_id}-P{pg.page_number:02d}",
                        issue_type="flattened_table",
                        severity="warning",
                        source_document_id=doc_id,
                        original_filename=doc.original_filename,
                        document_code=doc.document_code,
                        document_title=doc.document_title,
                        page_numbers=[pg.page_number],
                        title=f"Orphaned/flattened table fragment on page {pg.page_number} ({doc.original_filename})",
                        description=(
                            "Short ungridded tabular text detected at top of page outside PyMuPDF table boundaries "
                            "(likely a page-break continuation row whose borders/headers were not detected)."
                        ),
                        raw_evidence=[{"page": pg.page_number, "fragments": pg.suspected_flattened_tables}],
                        resolution_policy="Preserved raw text without silently reconstructing unverified cells.",
                    )
                )


def _audit_tables_and_corrupted_numbers(
    tables: list[ExtractedTable],
    clauses: list[PolicyClause],
    issues: list[DataQualityIssue],
) -> None:
    for tbl in tables:
        if tbl.validation_status != "verified":
            issues.append(
                DataQualityIssue(
                    issue_id=f"ISS-TBL-{tbl.table_id}",
                    issue_type="table_validation_warning",
                    severity="high" if tbl.validation_status == "failed" else "warning",
                    source_document_id=tbl.source_document_id,
                    original_filename=tbl.original_filename,
                    document_code=tbl.document_code,
                    document_title=tbl.document_title,
                    page_numbers=[tbl.page_start],
                    section_number=tbl.section_number,
                    section_title=tbl.section_title,
                    title=f"Table {tbl.table_id} validation status: {tbl.validation_status}",
                    description="; ".join(tbl.validation_notes) or "Table requires review.",
                    raw_evidence=[{"table_id": tbl.table_id, "sample_rows": tbl.raw_rows[:3]}],
                    resolution_policy="Preserved raw rows and validation_status; never silently repaired.",
                )
            )

    # Group corrupted numerical values by (doc_id, bad_token) so repeated occurrences
    # produce one consolidated, unique issue listing all affected pages and clause IDs.
    corrupt_groups: dict[tuple[str, str], list[PolicyClause]] = defaultdict(list)
    for cl in clauses:
        for fv in cl.financial_values:
            if fv.is_uncertain:
                corrupt_groups[(cl.source_document_id, fv.original_text)].append(cl)

    for (doc_id, bad_token), matched_clauses in sorted(corrupt_groups.items()):
        first = matched_clauses[0]
        pages = sorted({p for c in matched_clauses for p in range(c.page_start, c.page_end + 1)})
        cids = [c.clause_id for c in matched_clauses if c.clause_id]
        topics = sorted({c.topic for c in matched_clauses})
        issues.append(
            DataQualityIssue(
                issue_id=f"ISS-CORRUPT-{doc_id}-{re.sub(r'[^A-Za-z0-9]+', '_', bad_token).strip('_')}",
                issue_type="corrupted_numeric_value",
                severity="critical",
                source_document_id=doc_id,
                original_filename=first.original_filename,
                document_code=first.document_code,
                document_title=first.document_title,
                page_numbers=pages,
                section_number=first.section_number,
                section_title=first.section_title,
                clause_id=cids[0] if cids else None,
                title=f"Corrupted/uncertain numerical value '{bad_token}' in {first.document_title or first.original_filename}",
                description=(
                    f"Extracted malformed numeral '{bad_token}' across topic(s) {', '.join(topics[:3])} "
                    f"(occurrences: {len(matched_clauses)}, pages: {pages}). "
                    "Amount is ambiguous (e.g. missing trailing digit or misplaced comma) and has been marked uncertain."
                ),
                raw_evidence=[
                    {
                        "clause_record_id": c.clause_record_id,
                        "clause_id": c.clause_id,
                        "page": c.page_start,
                        "raw_text": c.raw_text,
                    }
                    for c in matched_clauses[:4]
                ],
                resolution_policy="Marked uncertain (amount=None); never guess or auto-repair corrupted financial values.",
            )
        )


def _audit_deduplication(
    documents: list[SourceDocument],
    dedup_records: list[DeduplicationRecord],
    clauses: list[PolicyClause],
    sections: list[ExtractedSection],
    issues: list[DataQualityIssue],
) -> None:
    doc_map = {d.source_document_id: d for d in documents}
    sec_by_id = {s.section_id: s for s in sections}
    cl_by_id = {c.clause_record_id: c for c in clauses}

    for rec in dedup_records:
        if rec.record_kind == "section":
            members = [sec_by_id[mid] for mid in rec.member_ids if mid in sec_by_id]
            doc_id = members[0].source_document_id
            pages = sorted({p for m in members for p in range(m.page_start, m.page_end + 1)})
        else:
            members = [cl_by_id[mid] for mid in rec.member_ids if mid in cl_by_id]
            doc_id = members[0].source_document_id
            pages = sorted({p for m in members for p in range(m.page_start, m.page_end + 1)})

        doc = doc_map[doc_id]
        issues.append(
            DataQualityIssue(
                issue_id=f"ISS-{rec.duplicate_group_id}",
                issue_type=rec.match_type,
                severity="info",
                source_document_id=doc_id,
                original_filename=doc.original_filename,
                document_code=doc.document_code,
                document_title=doc.document_title,
                page_numbers=pages,
                title=f"{rec.match_type.replace('_', ' ').title()} {rec.record_kind} group ({len(rec.member_ids)} occurrences)",
                description=f"{rec.rationale} Canonical record: {rec.canonical_id}.",
                raw_evidence=rec.member_provenance[:5],
                resolution_policy="Original records preserved with canonical_id linkage; no content deleted.",
            )
        )


def _audit_policy_conflicts(
    documents: list[SourceDocument],
    clauses: list[PolicyClause],
    issues: list[DataQualityIssue],
    conflicts: list[PolicyConflict],
) -> None:
    """Detect and preserve contradictory policy terms, SLAs, fees, and cross-references."""
    by_domain: dict[str, list[PolicyClause]] = defaultdict(list)
    doc_domain = {d.source_document_id: (d.expected_domain or d.source_document_id) for d in documents}
    for cl in clauses:
        by_domain[doc_domain[cl.source_document_id]].append(cl)

    # 1. Payments: Auto-reversal & delayed compensation SLA discrepancies
    pay_clauses = by_domain.get("Payments, UPI and Refund Settlement", [])
    sec2_comp = [c for c in pay_clauses if c.section_number == "2" and "compensates" in c.raw_text.lower()]
    sec21_slas = [c for c in pay_clauses if c.section_number == "21" and c.clause_type == "sla_row"]
    if sec2_comp and sec21_slas:
        discrepant_rows = [
            c for c in sec21_slas if "beyond t+5" in c.raw_text.lower() or "beyond t+1" in c.raw_text.lower() or "t + 1 day" in c.raw_text.lower()
        ]
        if discrepant_rows:
            issue_id = "ISS-CONFLICT-PAY-SLA"
            _mark_clauses_conflicted(sec2_comp + discrepant_rows, issue_id)
            pages = sorted({c.page_start for c in (sec2_comp + discrepant_rows)})
            desc = (
                "Section 2 (and FAQ Q002) state a universal T+2 business-day reversal SLA with ₹100/day "
                "compensation beyond T+2 business days. Section 21 Master Matrix instead lists P2P UPI Regulatory SLA "
                "as T+1 Day vs FinBase Standard SLA T+2 Business Days, IMPS compensation beyond T+1, and P2M/ATM/POS "
                "compensation only beyond T+5 (even where FinBase Standard SLA is T+2 or T+3 Business Days)."
            )
            issues.append(
                DataQualityIssue(
                    issue_id=issue_id,
                    issue_type="policy_conflict",
                    severity="high",
                    source_document_id=sec2_comp[0].source_document_id,
                    original_filename=sec2_comp[0].original_filename,
                    document_code=sec2_comp[0].document_code,
                    document_title=sec2_comp[0].document_title,
                    page_numbers=pages,
                    section_number="2 vs 21",
                    section_title="Failed Transactions TAT vs Master Auto-Reversal SLA Matrix",
                    title="Payment auto-reversal & delayed compensation SLA discrepancy",
                    description=desc,
                    raw_evidence=[
                        {"source": "Section 2", "page": sec2_comp[0].page_start, "raw_text": sec2_comp[0].raw_text},
                        *[
                            {"source": "Section 21", "page": r.page_start, "raw_text": r.raw_text}
                            for r in discrepant_rows
                        ],
                    ],
                    resolution_policy="Preserved as unresolved conflict; runtime must disclose both Section 2 and Section 21 SLAs.",
                )
            )
            conflicts.append(
                PolicyConflict(
                    conflict_id="CONF-PAY-SLA-001",
                    source_document_id=sec2_comp[0].source_document_id,
                    conflicting_values=[
                        "Section 2 / FAQ Q002: T+2 business days reversal SLA; ₹100/calendar day compensation beyond T+2",
                        "Section 21 P2P UPI: Regulatory T+1 Day vs FinBase Standard T+2 Business Days",
                        "Section 21 P2M/ATM/POS: Compensation begins beyond T+5 despite FinBase SLA T+2/T+3 Business Days",
                        "Section 21 IMPS: Compensation begins beyond T+1",
                    ],
                    source_sections=["2", "21", "23"],
                    source_pages=pages,
                    original_text=[sec2_comp[0].raw_text, *(r.raw_text for r in discrepant_rows)],
                    conflict_description=desc,
                    severity="high",
                    resolution_status="unresolved",
                )
            )

    # 2. Credit Cards: Luxe annual fee waiver period discrepancy (membership year vs calendar year)
    cc_clauses = by_domain.get("Credit Cards", [])
    membership_yr = [c for c in cc_clauses if "membership year" in c.raw_text.lower() and "waiv" in c.raw_text.lower()]
    calendar_yr = [c for c in cc_clauses if "calendar year" in c.raw_text.lower() and "waiv" in c.raw_text.lower()]
    if membership_yr and calendar_yr:
        issue_id = "ISS-CONFLICT-CC-WAIVER-PERIOD"
        _mark_clauses_conflicted(membership_yr + calendar_yr, issue_id)
        pages = sorted({c.page_start for c in (membership_yr + calendar_yr)})
        desc = (
            f"Section 1.2 (page {membership_yr[0].page_start}) specifies that the FinBase Luxe annual fee is waived "
            "if spend exceeds ₹1,20,000 in the 'preceding membership year', whereas Cardholder FAQ entries "
            f"({len(calendar_yr)} occurrences, starting page {calendar_yr[0].page_start}) cite Section 1.2 as "
            "'previous calendar year'."
        )
        issues.append(
            DataQualityIssue(
                issue_id=issue_id,
                issue_type="policy_conflict",
                severity="high",
                source_document_id=membership_yr[0].source_document_id,
                original_filename=membership_yr[0].original_filename,
                document_code=membership_yr[0].document_code,
                document_title=membership_yr[0].document_title,
                page_numbers=pages,
                section_number="1.2 vs 23",
                section_title="FinBase Luxe Annual Fee Waiver Spend Window",
                title="Credit card annual fee waiver period discrepancy (membership year vs calendar year)",
                description=desc,
                raw_evidence=[
                    {"source": "Section 1.2", "page": membership_yr[0].page_start, "raw_text": membership_yr[0].raw_text},
                    {"source": f"FAQ ({calendar_yr[0].clause_id})", "page": calendar_yr[0].page_start, "raw_text": calendar_yr[0].raw_text},
                ],
                resolution_policy="Preserved as unresolved conflict; surface both membership-year and calendar-year definitions.",
            )
        )
        conflicts.append(
            PolicyConflict(
                conflict_id="CONF-CC-WAIVER-001",
                source_document_id=membership_yr[0].source_document_id,
                conflicting_values=["preceding membership year", "previous calendar year"],
                source_sections=["1.2", "23"],
                source_pages=pages,
                original_text=[membership_yr[0].raw_text, calendar_yr[0].raw_text],
                conflict_description=desc,
                severity="high",
                resolution_status="unresolved",
            )
        )

    # 3. Savings Accounts: ATM fee GST rate discrepancy (18% GST vs unspecified GST)
    sav_clauses = by_domain.get("Savings Accounts and Banking Operations", [])
    atm_18_gst = [c for c in sav_clauses if "atm" in c.raw_text.lower() and "18% gst" in c.raw_text.lower()]
    atm_unspec_gst = [
        c for c in sav_clauses
        if "atm" in c.raw_text.lower() and "+ gst" in c.raw_text.lower() and "18% gst" not in c.raw_text.lower()
    ]
    if atm_18_gst and atm_unspec_gst:
        issue_id = "ISS-CONFLICT-SAV-ATM-GST"
        _mark_clauses_conflicted(atm_18_gst + atm_unspec_gst, issue_id)
        pages = sorted({c.page_start for c in (atm_18_gst + atm_unspec_gst)})
        desc = (
            f"Section 3 (page {atm_18_gst[0].page_start}) explicitly states 'I21 + 18% GST', whereas "
            f"Section 21 Master Schedule and FAQ entries ({len(atm_unspec_gst)} occurrences) state 'I21 + GST' "
            "without specifying the GST percentage."
        )
        issues.append(
            DataQualityIssue(
                issue_id=issue_id,
                issue_type="policy_conflict",
                severity="warning",
                source_document_id=atm_18_gst[0].source_document_id,
                original_filename=atm_18_gst[0].original_filename,
                document_code=atm_18_gst[0].document_code,
                document_title=atm_18_gst[0].document_title,
                page_numbers=pages,
                section_number="3 vs 21/23",
                section_title="Subsequent ATM Withdrawal Fee GST Specification",
                title="Savings ATM withdrawal fee GST specification discrepancy",
                description=desc,
                raw_evidence=[
                    {"source": "Section 3", "page": atm_18_gst[0].page_start, "raw_text": atm_18_gst[0].raw_text},
                    {"source": f"Section {atm_unspec_gst[0].section_number}", "page": atm_unspec_gst[0].page_start, "raw_text": atm_unspec_gst[0].raw_text},
                ],
                resolution_policy="Preserved discrepancy; cite Section 3 (18% GST) alongside Section 21 ('+ GST').",
            )
        )
        conflicts.append(
            PolicyConflict(
                conflict_id="CONF-SAV-ATM-GST-001",
                source_document_id=atm_18_gst[0].source_document_id,
                conflicting_values=["I21 + 18% GST", "I21 + GST (rate unspecified)"],
                source_sections=["3", "21", "23"],
                source_pages=pages,
                original_text=[atm_18_gst[0].raw_text, atm_unspec_gst[0].raw_text],
                conflict_description=desc,
                severity="warning",
                resolution_status="unresolved",
            )
        )

    # 4. Personal Loans: Mandate registration / e-sign fee range discrepancy (I150-I400 vs I150-I350)
    pl_clauses = by_domain.get("Personal Loans", [])
    mandate_400 = [c for c in pl_clauses if "e-mandate registration" in c.raw_text.lower() and "400" in c.raw_text]
    mandate_350 = [c for c in pl_clauses if "mandate registration" in c.raw_text.lower() and "350" in c.raw_text]
    if mandate_400 and mandate_350:
        issue_id = "ISS-CONFLICT-PL-MANDATE-FEE"
        _mark_clauses_conflicted(mandate_400 + mandate_350, issue_id)
        pages = sorted({c.page_start for c in (mandate_400 + mandate_350)})
        desc = (
            f"Section 4.2 (page {mandate_400[0].page_start}) specifies e-mandate registration and disbursal stamp duty "
            f"fees as 'I150 to I400', whereas Section 21 Master Schedule of Charges (page {mandate_350[0].page_start}) "
            "lists Mandate Registration / E-sign as 'I150 - I350 (State Stamp Duty)'."
        )
        issues.append(
            DataQualityIssue(
                issue_id=issue_id,
                issue_type="policy_conflict",
                severity="high",
                source_document_id=mandate_400[0].source_document_id,
                original_filename=mandate_400[0].original_filename,
                document_code=mandate_400[0].document_code,
                document_title=mandate_400[0].document_title,
                page_numbers=pages,
                section_number="4.2 vs 21",
                section_title="Mandate Registration & State Stamp Duty Fee Upper Bound",
                title="Personal loan mandate registration fee discrepancy (₹150-₹400 vs ₹150-₹350)",
                description=desc,
                raw_evidence=[
                    {"source": "Section 4.2", "page": mandate_400[0].page_start, "raw_text": mandate_400[0].raw_text},
                    {"source": "Section 21", "page": mandate_350[0].page_start, "raw_text": mandate_350[0].raw_text},
                ],
                resolution_policy="Preserved as unresolved conflict; never pick one bound silently.",
            )
        )
        conflicts.append(
            PolicyConflict(
                conflict_id="CONF-PL-MANDATE-001",
                source_document_id=mandate_400[0].source_document_id,
                conflicting_values=["I150 to I400", "I150 - I350"],
                source_sections=["4.2", "21"],
                source_pages=pages,
                original_text=[mandate_400[0].raw_text, mandate_350[0].raw_text],
                conflict_description=desc,
                severity="high",
                resolution_status="unresolved",
            )
        )

    # 5. Personal Loans: Foreclosure GST & wrong Section 4.1/4.2 cross-references in FAQs
    foreclose_no_gst = [
        c for c in pl_clauses if c.section_number == "6.2" and "foreclosure charge" in c.raw_text.lower() and "gst" not in c.raw_text.lower()
    ]
    foreclose_with_gst = [
        c for c in pl_clauses if "foreclosure" in c.raw_text.lower() and "18% gst" in c.raw_text.lower()
    ]
    if foreclose_no_gst and foreclose_with_gst:
        issue_id = "ISS-CONFLICT-PL-FORECLOSURE-GST"
        _mark_clauses_conflicted(foreclose_no_gst + foreclose_with_gst, issue_id)
        pages = sorted({c.page_start for c in (foreclose_no_gst + foreclose_with_gst)})
        desc = (
            "Section 6.2 states foreclosure charges (3% < 24 months; 1.5% >= 24 months) without mentioning GST, "
            "while Section 21 and FAQ entries add '18% GST Extra'. Additionally, FAQ items for foreclosure and "
            "part-prepayment mis-cite 'Section 4.2' and 'Section 4.1' (which cover APR and Processing Fees) "
            "instead of Sections 6.2 and 6.1."
        )
        issues.append(
            DataQualityIssue(
                issue_id=issue_id,
                issue_type="cross_reference_mismatch",
                severity="warning",
                source_document_id=foreclose_no_gst[0].source_document_id,
                original_filename=foreclose_no_gst[0].original_filename,
                document_code=foreclose_no_gst[0].document_code,
                document_title=foreclose_no_gst[0].document_title,
                page_numbers=pages,
                section_number="6.2 vs 21/23",
                section_title="Foreclosure Charge GST & FAQ Section Cross-References",
                title="Personal loan foreclosure GST omission and FAQ section cross-reference mismatch",
                description=desc,
                raw_evidence=[
                    {"source": "Section 6.2", "page": foreclose_no_gst[0].page_start, "raw_text": foreclose_no_gst[0].raw_text},
                    {"source": "Section 21/23", "page": foreclose_with_gst[0].page_start, "raw_text": foreclose_with_gst[0].raw_text},
                ],
                resolution_policy="Preserved discrepancy and cross-reference mismatch for SME verification.",
            )
        )
        conflicts.append(
            PolicyConflict(
                conflict_id="CONF-PL-FORECLOSURE-001",
                source_document_id=foreclose_no_gst[0].source_document_id,
                conflicting_values=[
                    "Section 6.2: 3% / 1.5% of outstanding principal (GST not stated)",
                    "Section 21 & FAQs: 3% / 1.5% + 18% GST Extra (FAQs mis-cite Section 4.1/4.2)",
                ],
                source_sections=["6.1", "6.2", "21", "23"],
                source_pages=pages,
                original_text=[foreclose_no_gst[0].raw_text, foreclose_with_gst[0].raw_text],
                conflict_description=desc,
                severity="warning",
                resolution_status="unresolved",
            )
        )

    # 6. KYC & Security: 2FA scope discrepancy
    kyc_clauses = by_domain.get("KYC Verification, Compliance and Security", [])
    twofa_general = [
        c for c in kyc_clauses
        if ("two-factor authentication" in c.raw_text.lower() or "2fa" in c.raw_text.lower())
        and "outward fund transfers" not in c.raw_text.lower()
        and c.clause_type == "guideline"
    ]
    twofa_scoped = [
        c for c in kyc_clauses
        if ("two-factor authentication" in c.raw_text.lower() or "2fa" in c.raw_text.lower())
        and "outward fund transfers and card transactions" in c.raw_text.lower()
    ]
    if twofa_general and twofa_scoped:
        issue_id = "ISS-CONFLICT-KYC-2FA-SCOPE"
        _mark_clauses_conflicted(twofa_general + twofa_scoped, issue_id)
        pages = sorted({c.page_start for c in (twofa_general + twofa_scoped)})
        desc = (
            f"Sections 7-20 (Standard *.2, {len(twofa_general)} occurrences) state generically "
            "'2FA enforcement for transactions above I2,000', whereas FAQ Q010/Q020/... "
            f"({len(twofa_scoped)} occurrences) attribute to Section 7 a narrower/different scope: "
            "'all outward fund transfers and card transactions exceeding I2,000'."
        )
        issues.append(
            DataQualityIssue(
                issue_id=issue_id,
                issue_type="policy_conflict",
                severity="warning",
                source_document_id=twofa_general[0].source_document_id,
                original_filename=twofa_general[0].original_filename,
                document_code=twofa_general[0].document_code,
                document_title=twofa_general[0].document_title,
                page_numbers=pages,
                section_number="7-20 vs 23",
                section_title="Two-Factor Authentication (2FA) Transaction Scope",
                title="KYC 2FA transaction scope discrepancy (all transactions > ₹2,000 vs outward & card > ₹2,000)",
                description=desc,
                raw_evidence=[
                    {"source": f"Section {twofa_general[0].section_number}", "page": twofa_general[0].page_start, "raw_text": twofa_general[0].raw_text},
                    {"source": f"FAQ ({twofa_scoped[0].clause_id})", "page": twofa_scoped[0].page_start, "raw_text": twofa_scoped[0].raw_text},
                ],
                resolution_policy="Preserved scope discrepancy; disclose both general and outward/card phrasing.",
            )
        )
        conflicts.append(
            PolicyConflict(
                conflict_id="CONF-KYC-2FA-001",
                source_document_id=twofa_general[0].source_document_id,
                conflicting_values=[
                    "Sections 7-20: transactions above I2,000",
                    "FAQ Q010..Q100: all outward fund transfers and card transactions exceeding I2,000",
                ],
                source_sections=["7-20", "23"],
                source_pages=pages,
                original_text=[twofa_general[0].raw_text, twofa_scoped[0].raw_text],
                conflict_description=desc,
                severity="warning",
                resolution_status="unresolved",
            )
        )


def run_data_quality_audit(
    documents: list[SourceDocument],
    pages: list[ExtractedPage],
    sections: list[ExtractedSection],
    tables: list[ExtractedTable],
    clauses: list[PolicyClause],
    dedup_records: list[DeduplicationRecord],
) -> tuple[list[DataQualityIssue], list[PolicyConflict]]:
    """Run all programmatic data-quality and conflict checks across extracted corpus."""
    issues: list[DataQualityIssue] = []
    conflicts: list[PolicyConflict] = []
    _audit_document_completeness(documents, issues)
    _audit_missing_toc_sections(documents, sections, issues)
    _audit_pages_and_currency(documents, pages, issues)
    _audit_tables_and_corrupted_numbers(tables, clauses, issues)
    _audit_deduplication(documents, dedup_records, clauses, sections, issues)
    _audit_policy_conflicts(documents, clauses, issues, conflicts)
    return issues, conflicts
