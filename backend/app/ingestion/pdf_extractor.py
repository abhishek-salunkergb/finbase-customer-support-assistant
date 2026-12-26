"""PyMuPDF-based PDF discovery, reading, table detection, and page-level QA."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any

import pymupdf

from ..core.logging import get_logger
from ..models.ingestion import ExtractedPage, SourceDocument, TocEntry
from .constants import EXPECTED_DOCUMENTS, LOW_TEXT_CHAR_THRESHOLD, PIPELINE_VERSION
from .normalizer import normalize_currency_text

logger = get_logger(__name__)

TOC_ENTRY_RE = re.compile(r"\[Section\s+(?P<num>\d+):\s+(?P<title>[^\]]+)\]\((?P<anchor>[^)]*)\)")
DOC_CODE_RE = re.compile(r"^Document Code\s*:\s*(.+)$", re.MULTILINE)
EFFECTIVE_DATE_RE = re.compile(r"^Effective Date\s*:\s*(.+)$", re.MULTILINE)
ISSUING_AUTHORITY_RE = re.compile(r"^Issuing Authority\s*:\s*(.+)$", re.MULTILINE)
CLASSIFICATION_RE = re.compile(r"^Classification\s*:\s*(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class RawTableCandidate:
    """Raw table extracted from a single PDF page prior to validation."""

    page_number: int
    bbox: tuple[float, float, float, float]
    raw_rows: list[list[str]]
    raw_table_text: str
    extraction_method: str


@dataclass(frozen=True)
class TextLineSpanInfo:
    """Line-level text with dominant font size and bold metadata from PyMuPDF dict."""

    page_number: int
    text: str
    y0: float
    x0: float
    max_font_size: float
    is_bold: bool


@dataclass
class DocumentExtractionBundle:
    """Complete raw extraction output for one source PDF."""

    source_document: SourceDocument
    pages: list[ExtractedPage]
    line_spans: list[TextLineSpanInfo]
    raw_tables: list[RawTableCandidate]


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_pdf_files(raw_dir: Path) -> list[Path]:
    """Discover all PDF files in raw_dir deterministically sorted by filename."""
    if not raw_dir.exists():
        return []
    return sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )


def _extract_document_title(first_page: pymupdf.Page, fallback_text: str) -> str | None:
    """Extract document title using largest bold text near the top of page 1."""
    page_dict = first_page.get_text("dict")
    title_fragments: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            line_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if not line_text:
                continue
            sizes = [float(span.get("size", 0.0)) for span in line.get("spans", []) if span.get("text", "").strip()]
            max_size = max(sizes) if sizes else 0.0
            if max_size >= 14.0 and line["bbox"][1] < 220:
                title_fragments.append((line["bbox"][1], line_text))

    if title_fragments:
        title_fragments.sort(key=lambda item: item[0])
        return " ".join(frag for _, frag in title_fragments).strip()

    for line in fallback_text.splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("Document Code"):
            return cleaned
    return None


def _map_expected_domain(document_code: str | None, document_title: str | None) -> str | None:
    """Map document identity strictly using extracted code and title (never filename)."""
    code_upper = (document_code or "").upper()
    title_lower = (document_title or "").lower()

    for spec in EXPECTED_DOCUMENTS:
        if any(code_upper.startswith(prefix) for prefix in spec.code_prefixes):
            return spec.domain_name

    for spec in EXPECTED_DOCUMENTS:
        if any(kw in title_lower for kw in spec.title_keywords):
            return spec.domain_name

    return None


def _detect_flattened_table_lines(
    line_spans: list[TextLineSpanInfo], page_tables: list[RawTableCandidate]
) -> list[str]:
    """Detect suspicious ungridded tabular rows at top of page outside PyMuPDF table bounding boxes."""
    suspects: list[str] = []
    short_prefix_lines: list[str] = []

    for span in line_spans[:20]:
        ln = span.text.strip()
        if not ln:
            continue
        if re.match(r"^(Section\s+\d+|Q\d{3}:|•\s|Document Code)", ln):
            break
        inside_extracted_table = any(
            (tbl.bbox[1] - 2.0) <= span.y0 <= (tbl.bbox[3] + 2.0)
            for tbl in page_tables
        )
        if not inside_extracted_table and len(ln) <= 45 and not ln.endswith("."):
            short_prefix_lines.append(ln)

    if len(short_prefix_lines) >= 3:
        suspects.append(" | ".join(short_prefix_lines))

    return suspects


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def _extract_page_line_spans(page: pymupdf.Page, page_number: int) -> list[TextLineSpanInfo]:
    """Extract ordered line spans with font size and bold flags for heading detection."""
    page_dict = page.get_text("dict")
    spans_out: list[TextLineSpanInfo] = []
    for block in page_dict.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            text_parts: list[str] = []
            max_size = 0.0
            bold_chars = 0
            total_chars = 0
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt:
                    continue
                text_parts.append(txt)
                stripped_len = len(txt.strip())
                if stripped_len:
                    size = float(span.get("size", 0.0))
                    max_size = max(max_size, size)
                    flags = int(span.get("flags", 0))
                    font_name = str(span.get("font", "")).lower()
                    is_span_bold = bool(flags & 16) or ("bold" in font_name)
                    total_chars += stripped_len
                    if is_span_bold:
                        bold_chars += stripped_len
            joined = "".join(text_parts).strip()
            if not joined:
                continue
            bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            spans_out.append(
                TextLineSpanInfo(
                    page_number=page_number,
                    text=joined,
                    y0=float(bbox[1]),
                    x0=float(bbox[0]),
                    max_font_size=round(max_size, 2),
                    is_bold=total_chars > 0 and (bold_chars / total_chars) >= 0.5,
                )
            )
    spans_out.sort(key=lambda s: (s.y0, s.x0))
    return spans_out


def extract_pdf_document(pdf_path: Path) -> DocumentExtractionBundle:
    """Open and extract one PDF document page-by-page using PyMuPDF."""
    file_sha256 = compute_file_sha256(pdf_path)
    file_size = pdf_path.stat().st_size
    now = datetime.now(tz=timezone.utc)
    warnings: list[str] = []

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:  # pragma: no cover - defensive guard for unreadable/corrupt PDFs
        logger.exception("Failed to open PDF", extra={"file": pdf_path.name})
        source_doc = SourceDocument(
            source_document_id=f"DOC-{file_sha256[:12]}",
            original_filename=pdf_path.name,
            file_path=str(pdf_path),
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            page_count=0,
            is_encrypted=False,
            extraction_status="failed",
            extraction_warnings=[f"Unreadable or corrupted PDF: {exc}"],
            extraction_timestamp=now,
            pipeline_version=PIPELINE_VERSION,
        )
        return DocumentExtractionBundle(
            source_document=source_doc, pages=[], line_spans=[], raw_tables=[]
        )

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            source_doc = SourceDocument(
                source_document_id=f"DOC-{file_sha256[:12]}",
                original_filename=pdf_path.name,
                file_path=str(pdf_path),
                file_sha256=file_sha256,
                file_size_bytes=file_size,
                page_count=doc.page_count,
                is_encrypted=True,
                extraction_status="failed",
                extraction_warnings=["PDF is password-encrypted and cannot be extracted."],
                extraction_timestamp=now,
                pipeline_version=PIPELINE_VERSION,
            )
            return DocumentExtractionBundle(
                source_document=source_doc, pages=[], line_spans=[], raw_tables=[]
            )

        if doc.page_count == 0:
            source_doc = SourceDocument(
                source_document_id=f"DOC-{file_sha256[:12]}",
                original_filename=pdf_path.name,
                file_path=str(pdf_path),
                file_sha256=file_sha256,
                file_size_bytes=file_size,
                page_count=0,
                is_encrypted=bool(doc.is_encrypted),
                extraction_status="failed",
                extraction_warnings=["PDF contains 0 pages."],
                extraction_timestamp=now,
                pipeline_version=PIPELINE_VERSION,
            )
            return DocumentExtractionBundle(
                source_document=source_doc, pages=[], line_spans=[], raw_tables=[]
            )

        first_page = doc[0]
        first_page_text = first_page.get_text("text")
        document_title = _extract_document_title(first_page, first_page_text)
        code_match = DOC_CODE_RE.search(first_page_text)
        date_match = EFFECTIVE_DATE_RE.search(first_page_text)
        auth_match = ISSUING_AUTHORITY_RE.search(first_page_text)
        class_match = CLASSIFICATION_RE.search(first_page_text)

        document_code = code_match.group(1).strip() if code_match else None
        effective_date = date_match.group(1).strip() if date_match else None
        issuing_authority = auth_match.group(1).strip() if auth_match else None
        classification = class_match.group(1).strip() if class_match else None
        expected_domain = _map_expected_domain(document_code, document_title)

        source_document_id = (
            document_code if document_code else f"DOC-{file_sha256[:12]}"
        )

        toc_entries = [
            TocEntry(
                section_number=m.group("num").strip(),
                section_title=m.group("title").strip(),
                anchor=m.group("anchor").strip() or None,
            )
            for m in TOC_ENTRY_RE.finditer(first_page_text)
        ]

        pages: list[ExtractedPage] = []
        all_line_spans: list[TextLineSpanInfo] = []
        all_raw_tables: list[RawTableCandidate] = []

        for page_index in range(doc.page_count):
            page_number = page_index + 1
            page = doc[page_index]
            raw_text = page.get_text("text")
            line_spans = _extract_page_line_spans(page, page_number)
            all_line_spans.extend(line_spans)

            # Extract tables only when vector line drawings exist on the page
            page_tables: list[RawTableCandidate] = []
            if page.get_drawings():
                found_tables = page.find_tables()
                for tbl in found_tables.tables:
                    extracted_rows = tbl.extract() or []
                    cleaned_rows = [[_clean_cell(c) for c in row] for row in extracted_rows]
                    if not cleaned_rows:
                        continue
                    raw_tbl_text = "\n".join(" | ".join(r) for r in cleaned_rows)
                    candidate = RawTableCandidate(
                        page_number=page_number,
                        bbox=tuple(round(float(x), 2) for x in tbl.bbox),  # type: ignore[arg-type]
                        raw_rows=cleaned_rows,
                        raw_table_text=raw_tbl_text,
                        extraction_method="pymupdf_find_tables",
                    )
                    page_tables.append(candidate)
                    all_raw_tables.append(candidate)

            norm_res = normalize_currency_text(raw_text)
            char_count = len(raw_text.strip())
            is_low_text = char_count < LOW_TEXT_CHAR_THRESHOLD
            has_replacement = "\ufffd" in raw_text
            suspected_flattened = _detect_flattened_table_lines(line_spans, page_tables)

            page_warnings: list[str] = []
            if is_low_text:
                page_warnings.append(
                    f"Low extracted text volume ({char_count} chars < {LOW_TEXT_CHAR_THRESHOLD})."
                )
            if has_replacement:
                page_warnings.append("Contains Unicode replacement characters (U+FFFD).")
            if norm_res.replacements:
                page_warnings.append(
                    f"Normalized {len(norm_res.replacements)} corrupted INR currency prefix(es) to '₹'."
                )
            if norm_res.corrupted_numeric_tokens:
                page_warnings.append(
                    "Detected corrupted/uncertain numeric token(s): "
                    + ", ".join(norm_res.corrupted_numeric_tokens)
                )
            if suspected_flattened:
                page_warnings.append(
                    "Detected potential flattened or orphaned table fragment outside detected table grid."
                )

            quality_status = "verified"
            if norm_res.corrupted_numeric_tokens or has_replacement:
                quality_status = "corrupted"
            elif suspected_flattened or is_low_text:
                quality_status = "uncertain"

            needs_manual = bool(
                is_low_text
                or has_replacement
                or norm_res.corrupted_numeric_tokens
                or suspected_flattened
            )

            pages.append(
                ExtractedPage(
                    page_id=f"{source_document_id}-P{page_number:03d}",
                    source_document_id=source_document_id,
                    original_filename=pdf_path.name,
                    page_number=page_number,
                    raw_text=raw_text,
                    normalized_text=norm_res.normalized_text,
                    char_count=char_count,
                    line_count=len(raw_text.splitlines()),
                    table_count=len(page_tables),
                    is_low_text=is_low_text,
                    has_replacement_chars=has_replacement,
                    currency_anomaly_count=len(norm_res.replacements)
                    + len(norm_res.corrupted_numeric_tokens),
                    corrupted_numeric_tokens=norm_res.corrupted_numeric_tokens,
                    suspected_flattened_tables=suspected_flattened,
                    warnings=page_warnings,
                    needs_manual_inspection=needs_manual,
                    extraction_method="pymupdf_text_dict_and_tables",
                    quality_status=quality_status,
                )
            )

        if not document_code:
            warnings.append("Document Code not detected on page 1.")
        if not expected_domain:
            warnings.append("Could not map document to one of the 6 expected FinBase domains.")

        source_doc = SourceDocument(
            source_document_id=source_document_id,
            original_filename=pdf_path.name,
            file_path=str(pdf_path),
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            document_code=document_code,
            document_title=document_title,
            expected_domain=expected_domain,
            effective_date=effective_date,
            issuing_authority=issuing_authority,
            classification=classification,
            page_count=doc.page_count,
            is_encrypted=bool(doc.is_encrypted),
            extraction_status="partial" if warnings else "success",
            extraction_warnings=warnings,
            toc_entries=toc_entries,
            extraction_timestamp=now,
            pipeline_version=PIPELINE_VERSION,
        )

        return DocumentExtractionBundle(
            source_document=source_doc,
            pages=pages,
            line_spans=all_line_spans,
            raw_tables=all_raw_tables,
        )
    finally:
        doc.close()
