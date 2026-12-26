"""Structure-aware section, table, and policy-clause parser."""

from dataclasses import dataclass
import hashlib
import re

from ..models.ingestion import (
    ExtractedPage,
    ExtractedSection,
    ExtractedTable,
    PolicyClause,
    SourceDocument,
)
from .normalizer import extract_financial_values, normalize_currency_text
from .pdf_extractor import DocumentExtractionBundle, TextLineSpanInfo

SECTION_HEADING_RE = re.compile(
    r"^Section\s+(?P<num>[A-Za-z0-9.\-]+)\s*:\s*(?P<title>.+)$"
)
SUBSECTION_HEADING_RE = re.compile(
    r"^(?P<num>\d+\.\d+)\s+(?P<title>.+)$"
)
FAQ_START_RE = re.compile(r"^(?P<qid>Q\d{3})\s*:\s*(?P<question>.+)$")
CLAUSE_REF_RE = re.compile(r"\[Reference[^\]]*:\s*Clause\s+(?P<cid>[A-Z0-9\-]+)\]", re.IGNORECASE)
STANDARD_CODE_RE = re.compile(r"\b(?P<code>FB-[A-Z0-9\-]+)\b")
ROW_CODE_RE = re.compile(r"^(?:PAY-ERR|CC-SEC|SAV-OPS|MET-PL)-\d+$")


@dataclass
class _SectionAccumulator:
    section_number: str
    section_title: str
    parent_section_number: str | None
    section_type: str
    page_start: int
    page_end: int
    heading_y0: float
    lines: list[str]
    table_excluded_lines: set[str] | None = None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _detect_heading(span: TextLineSpanInfo) -> tuple[str, str, str | None, str] | None:
    """Detect section or subsection headings using typography + structural patterns."""
    if not (span.is_bold and span.max_font_size >= 9.5):
        return None

    text = span.text.strip()
    sec_match = SECTION_HEADING_RE.match(text)
    if sec_match:
        sec_num = sec_match.group("num").strip()
        sec_title = sec_match.group("title").strip()
        parent = sec_num.split(".")[0] if "." in sec_num else None
        if "FAQ" in sec_title.upper():
            sec_type = "faq_directory"
        elif "-EXT-" in sec_num.upper() or "EXTENDED" in sec_title.upper():
            sec_type = "extended_annexure"
        elif "." in sec_num:
            sec_type = "subsection"
        else:
            sec_type = "policy_section"
        return sec_num, sec_title, parent, sec_type

    sub_match = SUBSECTION_HEADING_RE.match(text)
    if sub_match:
        sub_num = sub_match.group("num").strip()
        sub_title = sub_match.group("title").strip()
        parent = sub_num.split(".")[0]
        return sub_num, sub_title, parent, "subsection"

    return None


def _parse_sections(
    bundle: DocumentExtractionBundle,
) -> tuple[list[ExtractedSection], dict[str, tuple[int, float]]]:
    """Split a document's ordered line spans into ExtractedSection records and heading positions."""
    doc = bundle.source_document
    accumulators: list[_SectionAccumulator] = []
    current: _SectionAccumulator | None = None

    for span in bundle.line_spans:
        heading = _detect_heading(span)
        if heading is not None:
            sec_num, sec_title, parent, sec_type = heading
            if current is not None:
                accumulators.append(current)
            current = _SectionAccumulator(
                section_number=sec_num,
                section_title=sec_title,
                parent_section_number=parent,
                section_type=sec_type,
                page_start=span.page_number,
                page_end=span.page_number,
                heading_y0=span.y0,
                lines=[span.text],
            )
        elif current is not None:
            current.page_end = max(current.page_end, span.page_number)
            current.lines.append(span.text)

    if current is not None:
        accumulators.append(current)

    sections: list[ExtractedSection] = []
    heading_positions: dict[str, tuple[int, float]] = {}
    for idx, acc in enumerate(accumulators, start=1):
        raw_text = "\n".join(acc.lines).strip()
        norm_res = normalize_currency_text(raw_text)
        std_match = STANDARD_CODE_RE.search(raw_text)
        clause_id = std_match.group("code") if std_match else None

        quality_status = "verified"
        if norm_res.corrupted_numeric_tokens:
            quality_status = "corrupted"

        sec_id = f"{doc.source_document_id}-SEC-{acc.section_number}-{idx:03d}"
        heading_positions[sec_id] = (acc.page_start, acc.heading_y0)
        sections.append(
            ExtractedSection(
                section_id=sec_id,
                source_document_id=doc.source_document_id,
                original_filename=doc.original_filename,
                document_code=doc.document_code,
                document_title=doc.document_title,
                effective_date=doc.effective_date,
                page_start=acc.page_start,
                page_end=acc.page_end,
                section_number=acc.section_number,
                section_title=acc.section_title,
                parent_section_number=acc.parent_section_number,
                clause_id=clause_id,
                section_type=acc.section_type,  # type: ignore[arg-type]
                raw_text=raw_text,
                normalized_text=norm_res.normalized_text,
                raw_sha256=_sha256_text(raw_text),
                normalized_sha256=_sha256_text(norm_res.normalized_text),
                extraction_method="pymupdf_font_span_section_parser",
                quality_status=quality_status,
            )
        )

    return sections, heading_positions


def _find_section_for_table(
    sections: list[ExtractedSection],
    heading_positions: dict[str, tuple[int, float]],
    page_number: int,
    bbox_y0: float,
    fallback_text: str,
) -> tuple[str | None, str | None]:
    """Associate a table with the active section strictly above its (page, y0) coordinate."""
    # First check explicit row-ID prefixes like SAV-OPS-401 -> section 4, MET-PL-701 -> section 7
    id_match = re.search(r"\b(?:PAY-ERR|CC-SEC|SAV-OPS|MET-PL)-(\d{1,2})\d{2}\b", fallback_text)
    if id_match:
        target_num = id_match.group(1)
        for s in sections:
            if s.section_number == target_num:
                return s.section_number, s.section_title

    # Otherwise select the last non-FAQ heading appearing at or before (page_number, bbox_y0)
    best: ExtractedSection | None = None
    best_pos: tuple[int, float] = (-1, -1.0)
    for s in sections:
        if s.section_type == "faq_directory":
            continue
        sec_page, sec_y0 = heading_positions.get(s.section_id, (s.page_start, 0.0))
        if (sec_page, sec_y0) <= (page_number, bbox_y0) and (sec_page, sec_y0) > best_pos:
            best = s
            best_pos = (sec_page, sec_y0)

    if best is not None:
        return best.section_number, best.section_title
    return None, None


def _looks_like_data_row_without_header(
    candidate_first_row: list[str], previous_table: ExtractedTable | None
) -> bool:
    """Detect whether a table at the top of a page is a headerless continuation."""
    if not candidate_first_row:
        return False
    first_cell = candidate_first_row[0].strip()
    if ROW_CODE_RE.match(first_cell):
        return True
    if previous_table and len(candidate_first_row) == previous_table.column_count:
        if candidate_first_row != previous_table.headers:
            # Check if previous table headers were non-numeric descriptors while first row looks like data
            if any(k in first_cell.lower() for k in ("upi", "neft", "mobile app", "database", "fixed deposit", "cc-sec", "pay-err", "sav-ops", "met-pl")):
                return True
    return False


def _validate_and_build_tables(
    bundle: DocumentExtractionBundle,
    sections: list[ExtractedSection],
    heading_positions: dict[str, tuple[int, float]],
) -> list[ExtractedTable]:
    """Validate extracted raw tables, link page-break continuations, and preserve raw + structured rows."""
    doc = bundle.source_document
    tables_out: list[ExtractedTable] = []
    prev_table: ExtractedTable | None = None

    for idx, raw_tbl in enumerate(bundle.raw_tables, start=1):
        rows = raw_tbl.raw_rows
        if not rows:
            continue

        col_counts = {len(r) for r in rows}
        is_uniform_cols = len(col_counts) == 1
        col_count = len(rows[0])
        notes: list[str] = []

        sec_num, sec_title = _find_section_for_table(
            sections,
            heading_positions,
            raw_tbl.page_number,
            raw_tbl.bbox[1],
            raw_tbl.raw_table_text,
        )

        is_continuation = False
        continuation_of: str | None = None
        has_explicit_headers = True
        headers: list[str] = []
        inferred_headers: list[str] | None = None
        data_rows: list[list[str]] = []

        if (
            prev_table is not None
            and raw_tbl.page_number == prev_table.page_end + 1
            and raw_tbl.bbox[1] < 140.0
            and _looks_like_data_row_without_header(rows[0], prev_table)
        ):
            has_explicit_headers = False
            headers = []
            inferred_headers = prev_table.headers or prev_table.inferred_headers
            data_rows = rows
            if sec_num == prev_table.section_number:
                is_continuation = True
                continuation_of = prev_table.table_id
                notes.append(
                    f"Headerless page-break continuation of {prev_table.table_id} (page {prev_table.page_end}); "
                    "headers preserved as empty and reference headers stored separately in inferred_headers."
                )
            else:
                notes.append(
                    f"Headerless table fragment at top of page {raw_tbl.page_number} for Section {sec_num} "
                    f"(header row stranded on preceding page); headers preserved as empty and schema reference "
                    "stored separately in inferred_headers."
                )
        else:
            headers = rows[0]
            data_rows = rows[1:]
            if not data_rows:
                notes.append("Table contains a header row with zero data rows.")

        if not is_uniform_cols:
            notes.append(f"Inconsistent column counts across rows: {sorted(col_counts)}.")

        if any(not h.strip() for h in headers) and has_explicit_headers:
            notes.append("One or more table header cells are empty.")

        # Build structured row dicts using explicit headers or inferred headers (never silently overwriting headers)
        effective_keys = (
            headers
            if headers
            else (
                inferred_headers
                if inferred_headers and len(inferred_headers) == col_count
                else [f"column_{i+1}" for i in range(col_count)]
            )
        )

        structured_rows: list[dict[str, str]] = []
        normalized_structured_rows: list[dict[str, str]] = []
        corrupted_tokens_in_table: list[str] = []

        for row in data_rows:
            row_dict: dict[str, str] = {}
            norm_dict: dict[str, str] = {}
            row_label = row[0] if row else ""
            for col_i in range(max(len(effective_keys), len(row))):
                key = effective_keys[col_i] if col_i < len(effective_keys) else f"column_{col_i+1}"
                cell_val = row[col_i] if col_i < len(row) else ""
                row_dict[key] = cell_val
                # Provide section title + row label + column header as disambiguating financial context
                context_prefix = f"{sec_title or ''} | {row_label} | {key}:: "
                norm_res = normalize_currency_text(f"{context_prefix}{cell_val}")
                norm_cell = (
                    norm_res.normalized_text.split(":: ", 1)[1]
                    if ":: " in norm_res.normalized_text
                    else norm_res.normalized_text
                )
                norm_dict[key] = norm_cell
                if norm_res.corrupted_numeric_tokens:
                    corrupted_tokens_in_table.extend(norm_res.corrupted_numeric_tokens)
            structured_rows.append(row_dict)
            normalized_structured_rows.append(norm_dict)

        if corrupted_tokens_in_table:
            notes.append(
                "Corrupted/uncertain numeric cell values preserved without modification: "
                + ", ".join(sorted(set(corrupted_tokens_in_table)))
            )

        # Determine validation_status & quality_status honestly
        if not is_uniform_cols or col_count == 0 or not data_rows:
            validation_status = "failed"
        elif not has_explicit_headers or is_continuation or corrupted_tokens_in_table or any(not h.strip() for h in headers):
            validation_status = "uncertain"
        else:
            validation_status = "verified"

        quality_status = "verified"
        if corrupted_tokens_in_table:
            quality_status = "corrupted"
        elif validation_status in {"uncertain", "failed"}:
            quality_status = "uncertain"

        if is_continuation and prev_table is not None:
            sec_num = prev_table.section_number or sec_num
            sec_title = prev_table.section_title or sec_title

        table_obj = ExtractedTable(
            table_id=f"{doc.source_document_id}-TBL-P{raw_tbl.page_number:02d}-{idx:03d}",
            source_document_id=doc.source_document_id,
            original_filename=doc.original_filename,
            document_code=doc.document_code,
            document_title=doc.document_title,
            effective_date=doc.effective_date,
            page_start=raw_tbl.page_number,
            page_end=raw_tbl.page_number,
            section_number=sec_num,
            section_title=sec_title,
            bbox=raw_tbl.bbox,
            headers=headers,
            inferred_headers=inferred_headers,
            raw_rows=rows,
            structured_rows=structured_rows,
            normalized_structured_rows=normalized_structured_rows,
            raw_table_text=raw_tbl.raw_table_text,
            row_count=len(data_rows),
            column_count=col_count,
            has_explicit_headers=has_explicit_headers,
            is_continuation=is_continuation,
            continuation_of_table_id=continuation_of,
            validation_status=validation_status,
            validation_notes=notes,
            extraction_method=raw_tbl.extraction_method,
            quality_status=quality_status,
        )
        tables_out.append(table_obj)
        prev_table = table_obj

    return tables_out


def _classify_table_row_clause_type(table: ExtractedTable) -> str:
    title = (table.section_title or "").lower()
    headers_joined = " ".join(table.headers or table.inferred_headers or []).lower()
    if "fee" in title or "charge" in title or "fee" in headers_joined or "charge" in headers_joined:
        return "fee_row"
    if "rate" in title or "slab" in headers_joined or "rate" in headers_joined:
        return "rate_row"
    if "sla" in title or "compensation" in headers_joined:
        return "sla_row"
    if "limit" in headers_joined or "cap" in headers_joined:
        return "limit_row"
    return "table_row"


def _extract_clauses_from_sections_and_tables(
    doc: SourceDocument,
    pages: list[ExtractedPage],
    sections: list[ExtractedSection],
    tables: list[ExtractedTable],
) -> list[PolicyClause]:
    """Extract atomic PolicyClause records from FAQs, section rules/bullets, and tables."""
    clauses: list[PolicyClause] = []
    clause_seq = 0

    # 1. Extract clauses from sections (rules/bullets or FAQ items)
    for sec in sections:
        if sec.section_type == "faq_directory":
            # Parse Q001..Q100 blocks with their exact page numbers
            sec_pages = [p for p in pages if sec.page_start <= p.page_number <= sec.page_end]
            # Walk line-by-line tracking page numbers
            faq_blocks: list[tuple[str, int, int, list[str]]] = []
            cur_qid: str | None = None
            cur_p_start = sec.page_start
            cur_p_end = sec.page_start
            cur_lines: list[str] = []

            for pg in sec_pages:
                for line in pg.raw_text.splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("Section "):
                        continue
                    q_match = FAQ_START_RE.match(stripped)
                    if q_match:
                        if cur_qid is not None:
                            faq_blocks.append((cur_qid, cur_p_start, cur_p_end, cur_lines))
                        cur_qid = q_match.group("qid")
                        cur_p_start = pg.page_number
                        cur_p_end = pg.page_number
                        cur_lines = [stripped]
                    elif cur_qid is not None:
                        cur_p_end = pg.page_number
                        cur_lines.append(stripped)

            if cur_qid is not None:
                faq_blocks.append((cur_qid, cur_p_start, cur_p_end, cur_lines))

            for qid, p_start, p_end, block_lines in faq_blocks:
                clause_seq += 1
                raw_text = "\n".join(block_lines).strip()
                norm_res = normalize_currency_text(raw_text)
                fin_vals = extract_financial_values(
                    raw_text,
                    norm_res.normalized_text,
                    source_document_id=doc.source_document_id,
                    page_number=p_start,
                    applicability=sec.section_title,
                )
                ref_match = CLAUSE_REF_RE.search(raw_text)
                cid = ref_match.group("cid") if ref_match else qid
                topic = block_lines[0].split(":", 1)[1].strip() if ":" in block_lines[0] else qid
                quality_status = (
                    "corrupted"
                    if norm_res.corrupted_numeric_tokens or any(fv.is_uncertain for fv in fin_vals)
                    else "verified"
                )
                clauses.append(
                    PolicyClause(
                        clause_record_id=f"{doc.source_document_id}-CL-{clause_seq:04d}",
                        source_document_id=doc.source_document_id,
                        original_filename=doc.original_filename,
                        document_code=doc.document_code,
                        document_title=doc.document_title,
                        effective_date=doc.effective_date,
                        page_start=p_start,
                        page_end=p_end,
                        section_number=sec.section_number,
                        section_title=sec.section_title,
                        clause_id=cid,
                        clause_type="faq",
                        topic=topic,
                        raw_text=raw_text,
                        normalized_text=norm_res.normalized_text,
                        raw_sha256=_sha256_text(raw_text),
                        normalized_sha256=_sha256_text(norm_res.normalized_text),
                        financial_values=fin_vals,
                        extraction_method="pymupdf_faq_block_parser",
                        quality_status=quality_status,
                    )
                )
            continue

        # Non-FAQ section: extract bullet/rule/exclusion clauses while excluding embedded table cell lines
        section_table_lines = {
            cell.strip()
            for tbl in tables
            if tbl.section_number == sec.section_number
            for row in tbl.raw_rows
            for cell in row
            if cell.strip()
        }
        bullet_lines: list[str] = []
        for line in sec.raw_text.splitlines()[1:]:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped in section_table_lines:
                if bullet_lines:
                    clause_seq += 1
                    clauses.append(
                        _build_section_bullet_clause(
                            doc, sec, "\n".join(bullet_lines), clause_seq
                        )
                    )
                    bullet_lines = []
                continue
            if stripped.startswith("•") or re.match(r"^\d+\.\s+", stripped):
                if bullet_lines:
                    clause_seq += 1
                    clauses.append(
                        _build_section_bullet_clause(
                            doc, sec, "\n".join(bullet_lines), clause_seq
                        )
                    )
                bullet_lines = [stripped]
            elif bullet_lines:
                bullet_lines.append(stripped)

        if bullet_lines:
            clause_seq += 1
            clauses.append(
                _build_section_bullet_clause(
                    doc, sec, "\n".join(bullet_lines), clause_seq
                )
            )

    # 2. Extract structured PolicyClause per table row
    for tbl in tables:
        row_clause_type = _classify_table_row_clause_type(tbl)
        for row_idx, raw_row in enumerate(tbl.structured_rows):
            clause_seq += 1
            raw_text = " | ".join(f"{k}: {v}" for k, v in raw_row.items())
            norm_row = tbl.normalized_structured_rows[row_idx]
            norm_text = " | ".join(f"{k}: {v}" for k, v in norm_row.items())
            fin_vals = extract_financial_values(
                raw_text,
                norm_text,
                source_document_id=doc.source_document_id,
                page_number=tbl.page_start,
                applicability=tbl.section_title,
            )
            first_val = next(iter(raw_row.values()), "")
            cid = first_val if ROW_CODE_RE.match(first_val) else None
            topic = first_val or (tbl.section_title or tbl.table_id)
            quality_status = (
                "corrupted"
                if any(fv.is_uncertain for fv in fin_vals)
                else ("uncertain" if tbl.validation_status != "verified" else "verified")
            )
            clauses.append(
                PolicyClause(
                    clause_record_id=f"{doc.source_document_id}-CL-{clause_seq:04d}",
                    source_document_id=doc.source_document_id,
                    original_filename=doc.original_filename,
                    document_code=doc.document_code,
                    document_title=doc.document_title,
                    effective_date=doc.effective_date,
                    page_start=tbl.page_start,
                    page_end=tbl.page_end,
                    section_number=tbl.section_number or "UNASSIGNED",
                    section_title=tbl.section_title or "Unassigned Table",
                    clause_id=cid,
                    clause_type=row_clause_type,  # type: ignore[arg-type]
                    topic=topic,
                    raw_text=raw_text,
                    normalized_text=norm_text,
                    raw_sha256=_sha256_text(raw_text),
                    normalized_sha256=_sha256_text(norm_text),
                    financial_values=fin_vals,
                    extraction_method=tbl.extraction_method,
                    quality_status=quality_status,
                )
            )

    return clauses


def _build_section_bullet_clause(
    doc: SourceDocument,
    sec: ExtractedSection,
    raw_text: str,
    seq: int,
) -> PolicyClause:
    norm_res = normalize_currency_text(raw_text)
    fin_vals = extract_financial_values(
        raw_text,
        norm_res.normalized_text,
        source_document_id=doc.source_document_id,
        page_number=sec.page_start,
        applicability=sec.section_title,
    )
    inline_cid_match = re.match(
        r"^[•\s]*(?P<label>(?:Guideline|Protocol|Rule|Standard|Clause)\s+\d+\.\d+)\s*:",
        raw_text,
        re.IGNORECASE,
    )
    cid = inline_cid_match.group("label") if inline_cid_match else sec.clause_id
    topic = raw_text.lstrip("• ").split(":", 1)[0].strip()[:120]
    if "exclusion" in sec.section_title.lower() or "prohibited" in sec.section_title.lower():
        clause_type = "exclusion"
    elif inline_cid_match:
        clause_type = "guideline"
    else:
        clause_type = "rule"

    quality_status = (
        "corrupted"
        if norm_res.corrupted_numeric_tokens or any(fv.is_uncertain for fv in fin_vals)
        else "verified"
    )
    return PolicyClause(
        clause_record_id=f"{doc.source_document_id}-CL-{seq:04d}",
        source_document_id=doc.source_document_id,
        original_filename=doc.original_filename,
        document_code=doc.document_code,
        document_title=doc.document_title,
        effective_date=doc.effective_date,
        page_start=sec.page_start,
        page_end=sec.page_end,
        section_number=sec.section_number,
        section_title=sec.section_title,
        clause_id=cid,
        clause_type=clause_type,  # type: ignore[arg-type]
        topic=topic,
        raw_text=raw_text,
        normalized_text=norm_res.normalized_text,
        raw_sha256=_sha256_text(raw_text),
        normalized_sha256=_sha256_text(norm_res.normalized_text),
        financial_values=fin_vals,
        extraction_method="pymupdf_section_clause_parser",
        quality_status=quality_status,
    )


def parse_document_bundle(
    bundle: DocumentExtractionBundle,
) -> tuple[list[ExtractedSection], list[ExtractedTable], list[PolicyClause]]:
    """Parse sections, validated tables, and atomic policy clauses for a single document."""
    sections, heading_positions = _parse_sections(bundle)
    tables = _validate_and_build_tables(bundle, sections, heading_positions)
    clauses = _extract_clauses_from_sections_and_tables(
        bundle.source_document, bundle.pages, sections, tables
    )
    return sections, tables, clauses
