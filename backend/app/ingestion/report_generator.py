"""Markdown audit report generators for Phase 2 ingestion and data quality."""

from collections import Counter, defaultdict

from ..models.ingestion import (
    DataQualityIssue,
    DeduplicationRecord,
    ExtractedPage,
    ExtractedSection,
    ExtractedTable,
    PolicyClause,
    SourceDocument,
)
from .constants import PIPELINE_VERSION


def generate_ingestion_report_md(
    documents: list[SourceDocument],
    pages: list[ExtractedPage],
    sections: list[ExtractedSection],
    tables: list[ExtractedTable],
    clauses: list[PolicyClause],
    dedup_records: list[DeduplicationRecord],
    issues: list[DataQualityIssue],
) -> str:
    """Generate docs/ingestion_report.md from actual pipeline outputs."""
    sec_counts = Counter(s.source_document_id for s in sections)
    tbl_counts = Counter(t.source_document_id for t in tables)
    cl_counts = Counter(c.source_document_id for c in clauses)
    tbl_status_counts = Counter(t.validation_status for t in tables)

    lines: list[str] = [
        "# FinBase Phase 2 — Document Ingestion Report",
        "",
        f"- **Pipeline Version:** `{PIPELINE_VERSION}`",
        f"- **Total Source PDFs Processed:** {len(documents)}",
        f"- **Total Extracted Pages:** {len(pages)}",
        f"- **Total Extracted Sections:** {len(sections)}",
        f"- **Total Extracted Tables:** {len(tables)} "
        f"(verified={tbl_status_counts.get('verified', 0)}, "
        f"uncertain={tbl_status_counts.get('uncertain', 0)}, "
        f"failed={tbl_status_counts.get('failed', 0)})",
        f"- **Total Policy Clauses (Rules, FAQs, Table Rows):** {len(clauses)}",
        f"- **Deduplication Groups:** {len(dedup_records)}",
        f"- **Data Quality Issues Logged:** {len(issues)}",
        "",
        "---",
        "",
        "## 1. Source Document Inventory & Identity Mapping",
        "",
        "| Filename | Document Code | Mapped Domain | Title | Effective Date | Pages | Status | SHA-256 (prefix) |",
        "|---|---|---|---|---|---:|---|---|",
    ]

    for doc in documents:
        lines.append(
            f"| `{doc.original_filename}` | `{doc.document_code or 'N/A'}` | "
            f"{doc.expected_domain or 'Unmapped'} | {doc.document_title or 'N/A'} | "
            f"{doc.effective_date or 'N/A'} | {doc.page_count} | `{doc.extraction_status}` | "
            f"`{doc.file_sha256[:12]}...` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Extraction Counts per Document",
            "",
            "| Document | Sections | Tables | Policy Clauses | Pages Needing Inspection |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    pages_by_doc: dict[str, list[ExtractedPage]] = defaultdict(list)
    for pg in pages:
        pages_by_doc[pg.source_document_id].append(pg)

    for doc in documents:
        insp_count = sum(1 for p in pages_by_doc[doc.source_document_id] if p.needs_manual_inspection)
        lines.append(
            f"| `{doc.original_filename}` (`{doc.document_code}`) | "
            f"{sec_counts[doc.source_document_id]} | {tbl_counts[doc.source_document_id]} | "
            f"{cl_counts[doc.source_document_id]} | {insp_count} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Deduplication Summary",
            "",
            "| Record Kind | Match Type | Groups | Total Linked Records |",
            "|---|---|---:|---:|",
        ]
    )

    dedup_summary: dict[tuple[str, str], list[DeduplicationRecord]] = defaultdict(list)
    for rec in dedup_records:
        dedup_summary[(rec.record_kind, rec.match_type)].append(rec)
    for (kind, mtype), grp_list in sorted(dedup_summary.items()):
        total_members = sum(len(g.member_ids) for g in grp_list)
        lines.append(f"| {kind} | `{mtype}` | {len(grp_list)} | {total_members} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Representative Extraction Samples (with Provenance)",
            "",
        ]
    )

    # One representative section/clause and one representative table per document
    for doc in documents:
        doc_secs = [s for s in sections if s.source_document_id == doc.source_document_id and s.section_type == "policy_section"]
        doc_tbls = [t for t in tables if t.source_document_id == doc.source_document_id]
        lines.append(f"### {doc.original_filename} — `{doc.document_code}`")
        if doc_secs:
            sample_sec = doc_secs[0]
            excerpt = " ".join(sample_sec.normalized_text.splitlines()[:5])[:350]
            lines.append(
                f"- **Section Sample** (`Section {sample_sec.section_number}: {sample_sec.section_title}`, "
                f"pp. {sample_sec.page_start}-{sample_sec.page_end}):"
            )
            lines.append(f"  > {excerpt}")
        if doc_tbls:
            sample_tbl = doc_tbls[0]
            lines.append(
                f"- **Table Sample** (`{sample_tbl.table_id}`, p. {sample_tbl.page_start}, "
                f"validation=`{sample_tbl.validation_status}`, rows={sample_tbl.row_count}):"
            )
            if sample_tbl.headers:
                lines.append(f"  - Headers: `{' | '.join(sample_tbl.headers)}`")
            if sample_tbl.normalized_structured_rows:
                lines.append(f"  - Row 1: `{sample_tbl.normalized_structured_rows[0]}`")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Known Limitations (Phase 2 Scope)",
            "",
            "- Cross-page table splits are preserved as linked continuation fragments (`validation_status=\"uncertain\"`) rather than silently merged.",
            "- Corrupted numerals (`I5,00,0`, `I1,00,0`) are flagged and retained as uncertain (`amount=None`); no external authoritative correction sheet has been applied yet.",
            "- Embeddings, Qdrant indexing, BM25 indexing, Gemini generation, and frontend UI remain deferred to Phases 3-6.",
        ]
    )

    return "\n".join(lines) + "\n"


def generate_data_quality_report_md(
    documents: list[SourceDocument],
    pages: list[ExtractedPage],
    sections: list[ExtractedSection],
    tables: list[ExtractedTable],
    clauses: list[PolicyClause],
    dedup_records: list[DeduplicationRecord],
    issues: list[DataQualityIssue],
) -> str:
    """Generate docs/data_quality_report.md combining policy rules with actual Phase 2 audit evidence."""
    missing_issues = [i for i in issues if i.issue_type == "missing_toc_section"]
    conflict_issues = [i for i in issues if i.issue_type in {"policy_conflict", "cross_reference_mismatch"}]
    corrupt_issues = [i for i in issues if i.issue_type == "corrupted_numeric_value"]
    currency_issues = [i for i in issues if i.issue_type == "currency_symbol_corruption"]
    flattened_issues = [i for i in issues if i.issue_type == "flattened_table"]
    table_warn_issues = [i for i in issues if i.issue_type == "table_validation_warning"]
    exact_dups = [r for r in dedup_records if r.match_type == "exact_duplicate"]
    near_dups = [r for r in dedup_records if r.match_type == "near_duplicate"]

    lines: list[str] = [
        "# FinBase Knowledge Base — Data Quality Report (Phase 2 Audit)",
        "",
        f"- **Pipeline Version:** `{PIPELINE_VERSION}`",
        f"- **Documents Audited:** {len(documents)} / 6 expected",
        f"- **Total Issues Logged:** {len(issues)}",
        "",
        "## 1. Non-Fabrication & Financial Data Integrity Policy",
        "",
        "1. **No Silent Repairs:** Uncertain or corrupted financial values (`I5,00,0`, `I1,00,0`) are never auto-corrected by heuristics.",
        "2. **Preserve Conflicts:** Contradictory SLA, fee, waiver, and scope statements are preserved with `conflict_ids` and `quality_status=\"conflicted\"`.",
        "3. **Full Provenance:** Every section, table, clause, and quality issue links back to `source_document_id`, `original_filename`, `document_code`, `section_number`, and exact `page_numbers`.",
        "",
        "---",
        "",
        "## 2. Executive Defect Summary",
        "",
        "| Defect Category | Count | Severity | Status |",
        "|---|---:|---|---|",
        f"| Missing TOC Sections | {len(missing_issues)} | High | Unresolved (abstain on missing coverage) |",
        f"| Policy Conflicts & Cross-Ref Mismatches | {len(conflict_issues)} | High / Warning | Unresolved (disclose both sources) |",
        f"| Corrupted / Ambiguous Numerals | {len(corrupt_issues)} | Critical | Quarantined (`amount=None`, `is_uncertain=True`) |",
        f"| Corrupted INR Glyph (`'I'` -> `'₹'`) | {len(currency_issues)} docs | Warning | Context-normalized (`raw_text` preserved) |",
        f"| Table Validation Warnings (Continuations / Corrupted Cells) | {len(table_warn_issues)} | Warning / High | Preserved with `validation_status` |",
        f"| Orphaned / Flattened Table Fragments | {len(flattened_issues)} | Warning | Flagged for manual inspection |",
        f"| Exact Duplicate Groups | {len(exact_dups)} | Info | Linked to canonical IDs |",
        f"| Near-Duplicate Groups (Templated Sections & FAQs) | {len(near_dups)} | Info | Linked to canonical IDs |",
        "",
        "---",
        "",
        "## 3. Missing Sections Listed in Tables of Contents",
        "",
        "| Filename | Document Code | Missing Section | TOC Title |",
        "|---|---|---|---|",
    ]

    for iss in missing_issues:
        lines.append(
            f"| `{iss.original_filename}` | `{iss.document_code}` | "
            f"Section {iss.section_number} | {iss.section_title} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Conflicting Policy Values & Cross-Reference Discrepancies",
            "",
        ]
    )

    for iss in conflict_issues:
        lines.append(f"### {iss.issue_id}: {iss.title}")
        lines.append(f"- **Document:** `{iss.original_filename}` (`{iss.document_code}`)")
        lines.append(f"- **Pages:** {iss.page_numbers} | **Sections:** `{iss.section_number}`")
        lines.append(f"- **Details:** {iss.description}")
        for ev in iss.raw_evidence[:3]:
            snippet = str(ev.get("raw_text", "")).replace("\n", " ")[:260]
            lines.append(f"  - Evidence ({ev.get('source')}, p. {ev.get('page')}): `{snippet}`")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Corrupted or Uncertain Numerical Values",
            "",
        ]
    )

    for iss in corrupt_issues:
        lines.append(f"### {iss.issue_id}: {iss.title}")
        lines.append(f"- **Document:** `{iss.original_filename}` (`{iss.document_code}`)")
        lines.append(f"- **Pages:** {iss.page_numbers} | **Policy:** {iss.resolution_policy}")
        lines.append(f"- **Details:** {iss.description}")
        if iss.raw_evidence:
            ev0 = iss.raw_evidence[0]
            lines.append(f"  - Sample Evidence (p. {ev0.get('page')}, `{ev0.get('clause_id')}`): `{str(ev0.get('raw_text', ''))[:240]}`")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 6. Currency Symbol Extraction Anomaly Note",
            "",
            "All six FinBase PDFs exhibited a font/encoding extraction artifact where the Indian Rupee symbol (`₹`) "
            "extracted as capital **`I`** (e.g., `I1,000`, `I50,00,000`, `I999`, `I1.2L`, `I21`) rather than `'n'`. "
            "Zero `n<digit>` currency corruptions were present in the six supplied PDFs, though the normalizer supports both `'I'` and `'n'` "
            "whenever unambiguous currency context is present.",
            "",
            "---",
            "",
            "## 7. Pages Requiring Manual Inspection",
            "",
        ]
    )

    pages_by_doc: dict[str, list[ExtractedPage]] = defaultdict(list)
    for pg in pages:
        if pg.needs_manual_inspection:
            pages_by_doc[pg.original_filename].append(pg)

    for fname, flagged_pages in sorted(pages_by_doc.items()):
        page_nums = [p.page_number for p in flagged_pages]
        reasons = sorted({w for p in flagged_pages for w in p.warnings if "Normalized" not in w})
        lines.append(f"- **`{fname}`** — Pages `{page_nums}`: {'; '.join(reasons)}")

    return "\n".join(lines) + "\n"
