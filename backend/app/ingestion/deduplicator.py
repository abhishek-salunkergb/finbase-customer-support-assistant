"""Safe exact and near-duplicate detection that preserves provenance and numerical integrity."""

from collections import defaultdict
import re

from ..models.ingestion import (
    DeduplicationRecord,
    ExtractedSection,
    PolicyClause,
)

# Normalizes purely structural/template counters (section index, FAQ Q001, case 12, code 0012)
# WITHOUT erasing financial numbers, currency amounts, percentages, or dates.
STRUCTURAL_COUNTER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bQ\d{3}\b"), "Q<N>"),
    (re.compile(r"\((?:Wealth product query|Payment incident case|Card operational case|Operational inquiry|Operational case|Security case)\s+\d+\)", re.IGNORECASE), "(<CASE_N>)"),
    (re.compile(r"\b(?:FB-[A-Z]+(?:-[A-Z]+)*|WLTH-[A-Z]+|PAY-[A-Z]+|CC-[A-Z]+|SAV-[A-Z]+|PL-[A-Z]+|SEC-[A-Z]+|KYC-[A-Z]+|MET-PL|WLT-CAT|REG)-\d+\b"), "<CODE_ID>"),
    (re.compile(r"\b(?:Guideline|Protocol|Rule|Standard|Clause)\s+\d+\.\d+\b", re.IGNORECASE), "<ITEM_ID>"),
    (re.compile(r"\bSection\s+\d+\s*:", re.IGNORECASE), "Section <N>:"),
    (re.compile(r"\bStandards?\s+\d+\b", re.IGNORECASE), "Standards <N>"),
    (re.compile(r"\bExtended Operational Protocol\s+\d+\b", re.IGNORECASE), "Extended Operational Protocol <N>"),
    (re.compile(r"\bnode\s+\d+\b", re.IGNORECASE), "node <N>"),
    (re.compile(r"\bProduct code\s+[A-Z0-9\-]+\b", re.IGNORECASE), "Product code <CAT>"),
    (re.compile(r"\bloan tier code\s+[A-Z0-9\-]+\b", re.IGNORECASE), "loan tier code <TIER>"),
    (re.compile(r"\btier\s+[A-Z0-9\-]+\b", re.IGNORECASE), "tier <TIER>"),
    (re.compile(r"\bRisk Level\s+\d+\b", re.IGNORECASE), "Risk Level <N>"),
)

FINANCIAL_GUARD_RE = re.compile(
    r"(?:₹\s*\d[\d,]*(?:\.\d+)?[LkCr]*|\b[In]\d[\d,]*(?:\.\d+)?[LkCr]*|\d+(?:\.\d+)?\s*%|\bT\s*\+\s*\d+|\b\d{4}-\d{2}-\d{2}\b)"
)


def _structural_template_key(text: str) -> str:
    """Create a template-normalized key by masking only structural identifiers/counters."""
    out = text
    for pattern, repl in STRUCTURAL_COUNTER_PATTERNS:
        out = pattern.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip().lower()


def _financial_signature(text: str) -> tuple[str, ...]:
    """Extract sorted financial/date tokens so records with different numbers are NEVER merged."""
    return tuple(sorted(m.group(0).strip() for m in FINANCIAL_GUARD_RE.finditer(text)))


def deduplicate_sections(
    sections: list[ExtractedSection],
) -> tuple[list[ExtractedSection], list[DeduplicationRecord]]:
    """Identify exact and near-duplicate sections while keeping every original record intact."""
    dedup_records: list[DeduplicationRecord] = []
    group_counter = 0

    # 1. Exact duplicate pass (by document + effective_date + normalized_sha256)
    exact_buckets: dict[tuple[str, str | None, str], list[ExtractedSection]] = defaultdict(list)
    for sec in sections:
        exact_buckets[(sec.source_document_id, sec.effective_date, sec.normalized_sha256)].append(sec)

    assigned_ids: set[str] = set()
    for (_doc_id, _eff, _sha), group in exact_buckets.items():
        if len(group) <= 1:
            continue
        group_counter += 1
        group_id = f"DEDUP-SEC-EXACT-{group_counter:04d}"
        canonical = group[0]
        canonical.duplicate_status = "canonical"
        canonical.canonical_id = canonical.section_id
        canonical.duplicate_group_id = group_id
        assigned_ids.add(canonical.section_id)
        for dup in group[1:]:
            dup.duplicate_status = "exact_duplicate"
            dup.canonical_id = canonical.section_id
            dup.duplicate_group_id = group_id
            assigned_ids.add(dup.section_id)
        dedup_records.append(
            DeduplicationRecord(
                duplicate_group_id=group_id,
                record_kind="section",
                match_type="exact_duplicate",
                canonical_id=canonical.section_id,
                member_ids=[s.section_id for s in group],
                member_provenance=[
                    {
                        "section_id": s.section_id,
                        "section_number": s.section_number,
                        "page_start": s.page_start,
                        "page_end": s.page_end,
                    }
                    for s in group
                ],
                rationale="Identical normalized section text SHA-256 within the same document.",
            )
        )

    # 2. Near-duplicate pass (templated operational sections, guarded by effective_date + financial signature)
    near_buckets: dict[tuple[str, str | None, str, tuple[str, ...]], list[ExtractedSection]] = defaultdict(list)
    for sec in sections:
        if sec.section_id in assigned_ids:
            continue
        key = (
            sec.source_document_id,
            sec.effective_date,
            _structural_template_key(sec.normalized_text),
            _financial_signature(sec.normalized_text),
        )
        near_buckets[key].append(sec)

    for (_doc_id, _eff, _tpl, _fin), group in near_buckets.items():
        if len(group) <= 1:
            continue
        group_counter += 1
        group_id = f"DEDUP-SEC-NEAR-{group_counter:04d}"
        canonical = group[0]
        canonical.duplicate_status = "canonical"
        canonical.canonical_id = canonical.section_id
        canonical.duplicate_group_id = group_id
        for dup in group[1:]:
            dup.duplicate_status = "near_duplicate"
            dup.canonical_id = canonical.section_id
            dup.duplicate_group_id = group_id
        dedup_records.append(
            DeduplicationRecord(
                duplicate_group_id=group_id,
                record_kind="section",
                match_type="near_duplicate",
                canonical_id=canonical.section_id,
                member_ids=[s.section_id for s in group],
                member_provenance=[
                    {
                        "section_id": s.section_id,
                        "section_number": s.section_number,
                        "section_title": s.section_title,
                        "page_start": s.page_start,
                        "page_end": s.page_end,
                    }
                    for s in group
                ],
                rationale=(
                    "Templated repeated section differing only in sequential section/code identifiers "
                    "with identical financial values and policy terms."
                ),
            )
        )

    return sections, dedup_records


def deduplicate_clauses(
    clauses: list[PolicyClause],
) -> tuple[list[PolicyClause], list[DeduplicationRecord]]:
    """Identify exact and near-duplicate clauses (FAQs/guidelines/rows) without erasing numbers or provenance."""
    dedup_records: list[DeduplicationRecord] = []
    group_counter = 0
    assigned_ids: set[str] = set()

    # 1. Exact duplicate pass (by document + effective_date + clause_type + normalized_sha256)
    exact_buckets: dict[tuple[str, str | None, str, str], list[PolicyClause]] = defaultdict(list)
    for cl in clauses:
        exact_buckets[(cl.source_document_id, cl.effective_date, cl.clause_type, cl.normalized_sha256)].append(cl)

    for (_doc_id, _eff, _ctype, _sha), group in exact_buckets.items():
        if len(group) <= 1:
            continue
        group_counter += 1
        group_id = f"DEDUP-CL-EXACT-{group_counter:04d}"
        canonical = group[0]
        canonical.duplicate_status = "canonical"
        canonical.canonical_id = canonical.clause_record_id
        canonical.duplicate_group_id = group_id
        assigned_ids.add(canonical.clause_record_id)
        for dup in group[1:]:
            dup.duplicate_status = "exact_duplicate"
            dup.canonical_id = canonical.clause_record_id
            dup.duplicate_group_id = group_id
            assigned_ids.add(dup.clause_record_id)
        dedup_records.append(
            DeduplicationRecord(
                duplicate_group_id=group_id,
                record_kind="clause",
                match_type="exact_duplicate",
                canonical_id=canonical.clause_record_id,
                member_ids=[c.clause_record_id for c in group],
                member_provenance=[
                    {
                        "clause_record_id": c.clause_record_id,
                        "clause_id": c.clause_id,
                        "section_number": c.section_number,
                        "page_start": c.page_start,
                    }
                    for c in group
                ],
                rationale="Identical normalized clause text SHA-256.",
            )
        )

    # 2. Near-duplicate pass (e.g. repeated Q001/Q011/Q021 FAQs or repeated guideline/table rows)
    near_buckets: dict[tuple[str, str | None, str, str, tuple[str, ...]], list[PolicyClause]] = defaultdict(list)
    for cl in clauses:
        if cl.clause_record_id in assigned_ids:
            continue
        tpl = _structural_template_key(cl.normalized_text)
        fin_sig = _financial_signature(cl.normalized_text)
        near_buckets[(cl.source_document_id, cl.effective_date, cl.clause_type, tpl, fin_sig)].append(cl)

    for (_doc_id, _eff, _ctype, _tpl, _fin), group in near_buckets.items():
        if len(group) <= 1:
            continue
        group_counter += 1
        group_id = f"DEDUP-CL-NEAR-{group_counter:04d}"
        canonical = group[0]
        canonical.duplicate_status = "canonical"
        canonical.canonical_id = canonical.clause_record_id
        canonical.duplicate_group_id = group_id
        for dup in group[1:]:
            dup.duplicate_status = "near_duplicate"
            dup.canonical_id = canonical.clause_record_id
            dup.duplicate_group_id = group_id
        dedup_records.append(
            DeduplicationRecord(
                duplicate_group_id=group_id,
                record_kind="clause",
                match_type="near_duplicate",
                canonical_id=canonical.clause_record_id,
                member_ids=[c.clause_record_id for c in group],
                member_provenance=[
                    {
                        "clause_record_id": c.clause_record_id,
                        "clause_id": c.clause_id,
                        "section_number": c.section_number,
                        "page_start": c.page_start,
                    }
                    for c in group
                ],
                rationale=(
                    "Repeated policy clause/FAQ differing only in sequential item/case/code identifiers "
                    "with identical financial values, units, and policy conditions."
                ),
            )
        )

    return clauses, dedup_records
