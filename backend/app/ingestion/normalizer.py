"""Context-aware currency normalization and structured financial value extraction."""

from decimal import Decimal, InvalidOperation
import re
from dataclasses import dataclass

from ..models.ingestion import FinancialValue

# Matches candidate corrupted Rupee tokens where 'I' or 'n' immediately precedes digits.
# Note: numeral must end with a digit so trailing sentence commas (e.g. "I1,000,") are not captured.
# Examples: I1,000 | I50,00,000 | I1.2L | I5,00,0 | n500
CANDIDATE_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?P<prefix>[In])\s?(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)(?P<scale>[LkCr]+)?(?![A-Za-z0-9_%])"
)

# Valid Indian grouping (e.g. 1,00,000 or 50,00,000 or 1,20,000) or standard western (10,000 / 1,000)
VALID_INDIAN_GROUPING_RE = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?$")
VALID_WESTERN_GROUPING_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
PLAIN_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")

# Tokens that immediately precede numbers in non-currency identifiers (must NOT be normalized)
NON_CURRENCY_PRECEDING_RE = re.compile(
    r"\b(?:ISO|Section|Clause|Rule|Standard|Protocol|Guideline|Item|Tier|Level|PCI-DSS|TLS|AES|SOC|V|Form|Node|Case)\s*$",
    re.IGNORECASE,
)

# Surrounding context cues confirming currency intent
CURRENCY_CONTEXT_RE = re.compile(
    r"\b(?:rs\.?|inr|rupee|deposit|fee|fees|charge|charges|limit|limits|cap|capped|balance|minimum|min|"
    r"maximum|max|waiv(?:ed|er)?|above|below|exceed(?:ing|s)?|up\s*to|salary|income|compensation|"
    r"per\s+day|per\s+month|per\s+year|per\s+transaction|per\s+bounce|gst|sip|fd|loan|emi|spend|"
    r"spends|penalty|over-limit|withdraw(?:al|als)?|purchase|buy|lump|insured|threshold|lakhs?|"
    r"lifetime\s+free|annual\s+membership|closure|late\s+payment|replacement|card)\b|[><=\-\+]",
    re.IGNORECASE,
)

# Range / percentage / duration extraction patterns
CURRENCY_RANGE_RE = re.compile(
    r"(?P<raw>(?:₹|[In])\s?(?P<min>\d(?:[\d,]*\d)?(?:\.\d+)?)\s*(?:-|to)\s*(?:₹|[In])\s?(?P<max>\d(?:[\d,]*\d)?(?:\.\d+)?))",
    re.IGNORECASE,
)
PERCENT_RE = re.compile(
    r"(?P<raw>(?P<val>\d+(?:\.\d+)?)\s*%\s*(?P<suffix>p\.a\.|per\s+annum|per\s+month|p\.m\.|GST)?)",
    re.IGNORECASE,
)
TAT_SLA_RE = re.compile(
    r"(?P<raw>T\s*\+\s*(?P<days>\d+)\s*(?P<unit>business\s+days?|working\s+days?|calendar\s+days?|days?)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CurrencyNormalizationResult:
    """Result of context-aware currency symbol normalization on a text span."""

    normalized_text: str
    replacements: list[dict[str, str]]
    corrupted_numeric_tokens: list[str]


def is_valid_number_grouping(num_str: str) -> bool:
    """Return True if numeral uses valid ungrouped, Indian, or Western comma grouping."""
    if "," not in num_str:
        return bool(PLAIN_NUMBER_RE.match(num_str))
    return bool(
        VALID_INDIAN_GROUPING_RE.match(num_str)
        or VALID_WESTERN_GROUPING_RE.match(num_str)
    )


def _has_indian_comma_grouping(num_str: str) -> bool:
    return bool(re.match(r"^\d{1,2}(?:,\d{2})+,\d{1,3}(?:\.\d+)?$", num_str))


def _is_unambiguous_currency(
    full_text: str, start: int, end: int, prefix: str, num_str: str, scale: str | None
) -> bool:
    """Determine if a prefixed token like 'I1,000' or 'n500' is unambiguously INR currency."""
    before = full_text[max(0, start - 30) : start]
    if NON_CURRENCY_PRECEDING_RE.search(before):
        return False

    # Prefix 'I' or 'n' followed immediately by Indian comma formatting or 'L'/'Cr' scale is strong evidence
    if scale and scale.upper() in {"L", "CR"}:
        return True
    if _has_indian_comma_grouping(num_str):
        return True

    # For 'I' + digits without Indian commas (e.g. I100, I999, I1,000, I500), check nearby financial context
    window = full_text[max(0, start - 80) : min(len(full_text), end + 80)]
    if prefix == "I" and CURRENCY_CONTEXT_RE.search(window):
        return True
    if prefix == "n" and CURRENCY_CONTEXT_RE.search(window) and ("," in num_str or len(num_str) >= 2):
        return True
    return False


def normalize_currency_text(text: str) -> CurrencyNormalizationResult:
    """Normalize unambiguous corrupted Rupee prefixes ('I' or 'n') to '₹' without altering uncertain numbers."""
    if not text:
        return CurrencyNormalizationResult(
            normalized_text=text, replacements=[], corrupted_numeric_tokens=[]
        )

    replacements: list[dict[str, str]] = []
    corrupted_tokens: list[str] = []
    pieces: list[str] = []
    last_idx = 0

    for match in CANDIDATE_CURRENCY_RE.finditer(text):
        start, end = match.span()
        token = match.group(0)
        prefix = match.group("prefix")
        num_str = match.group("num")
        scale = match.group("scale")

        if not _is_unambiguous_currency(text, start, end, prefix, num_str, scale):
            continue

        pieces.append(text[last_idx:start])

        if not is_valid_number_grouping(num_str):
            # Preserve the corrupted token untouched so downstream never assumes a fixed number
            corrupted_tokens.append(token)
            pieces.append(token)
            last_idx = end
            continue

        normalized_token = f"₹{num_str}{scale or ''}"
        replacements.append(
            {
                "original": token,
                "normalized": normalized_token,
                "reason": f"Unambiguous INR currency context for prefix '{prefix}'",
            }
        )
        pieces.append(normalized_token)
        last_idx = end

    pieces.append(text[last_idx:])

    # Also detect any standalone malformed comma-grouped numbers (even with ₹ or no prefix)
    for num_match in re.finditer(r"(?<![A-Za-z0-9_])(?:[₹In])?\d(?:,\d+)+(?:\.\d+)?(?![A-Za-z0-9_])", text):
        cand = num_match.group(0)
        stripped = cand.lstrip("₹In")
        if not is_valid_number_grouping(stripped) and cand not in corrupted_tokens:
            corrupted_tokens.append(cand)

    return CurrencyNormalizationResult(
        normalized_text="".join(pieces),
        replacements=replacements,
        corrupted_numeric_tokens=corrupted_tokens,
    )


def _to_decimal_str(num_str: str, scale: str | None = None) -> str | None:
    """Convert valid numeric text (optionally with L/Cr scale) into an exact Decimal string."""
    if not is_valid_number_grouping(num_str):
        return None
    try:
        val = Decimal(num_str.replace(",", ""))
    except InvalidOperation:
        return None
    if scale:
        s_upper = scale.upper()
        if s_upper == "L":
            val *= Decimal("100000")
        elif s_upper == "CR":
            val *= Decimal("10000000")
    # Normalize trailing scientific notation away cleanly
    return format(val.normalize(), "f") if "." in str(val) else str(val)


def _infer_currency_unit_and_condition(window: str) -> tuple[str | None, str | None]:
    lower = window.lower()
    unit: str | None = None
    if "per day" in lower or "/day" in lower or "calendar day" in lower:
        unit = "per_day"
    elif "per month" in lower or "/mo" in lower or "monthly" in lower:
        unit = "per_month"
    elif "per year" in lower or "annual" in lower or "p.a." in lower:
        unit = "per_year"
    elif "per transaction" in lower or "per booking" in lower or "per bounce" in lower:
        unit = "per_transaction"

    condition: str | None = None
    if "exceed" in lower or "above" in lower or ">" in lower:
        condition = "threshold_above"
    elif "up to" in lower or "capped at" in lower or "maximum" in lower or "max " in lower:
        condition = "upper_bound"
    elif "minimum" in lower or "min " in lower or "at least" in lower or "starting" in lower:
        condition = "lower_bound"
    return unit, condition


def extract_financial_values(
    raw_text: str,
    normalized_text: str | None = None,
    *,
    source_document_id: str | None = None,
    page_number: int | None = None,
    applicability: str | None = None,
) -> list[FinancialValue]:
    """Extract structured currency amounts, ranges, rates, SLAs, and corrupted values."""
    norm_text = normalized_text if normalized_text is not None else normalize_currency_text(raw_text).normalized_text
    values: list[FinancialValue] = []
    seen_spans: set[tuple[int, int]] = set()

    # 1. Currency ranges like "I150 - I350" or "I150 to I400"
    for match in CURRENCY_RANGE_RE.finditer(raw_text):
        start, end = match.span()
        min_raw = match.group("min")
        max_raw = match.group("max")
        min_dec = _to_decimal_str(min_raw)
        max_dec = _to_decimal_str(max_raw)
        is_uncertain = min_dec is None or max_dec is None
        seen_spans.add((start, end))
        values.append(
            FinancialValue(
                original_text=match.group("raw"),
                normalized_text=None if is_uncertain else f"₹{min_raw} - ₹{max_raw}",
                currency="INR",
                lower_bound=min_dec,
                upper_bound=max_dec,
                min_inclusive=True,
                max_inclusive=True,
                applicability=applicability,
                is_uncertain=is_uncertain,
                normalization_reason=(
                    "Malformed number grouping in range"
                    if is_uncertain
                    else "Unambiguous INR currency range normalized to ₹ endpoints"
                ),
                source_document_id=source_document_id,
                page_number=page_number,
            )
        )

    # 2. Individual currency amounts (including corrupted ones like I5,00,0 or I1,00,0)
    for match in CANDIDATE_CURRENCY_RE.finditer(raw_text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in seen_spans):
            continue
        prefix = match.group("prefix")
        num_str = match.group("num")
        scale = match.group("scale")
        if not _is_unambiguous_currency(raw_text, start, end, prefix, num_str, scale):
            continue

        window = raw_text[max(0, start - 60) : min(len(raw_text), end + 60)]
        unit, condition = _infer_currency_unit_and_condition(window)
        dec_str = _to_decimal_str(num_str, scale)
        if dec_str is None:
            values.append(
                FinancialValue(
                    original_text=match.group(0),
                    normalized_text=None,
                    currency="INR",
                    amount=None,
                    unit=unit,
                    condition=condition,
                    applicability=applicability,
                    is_uncertain=True,
                    normalization_reason=f"Corrupted/truncated numeral grouping '{num_str}' preserved as uncertain",
                    source_document_id=source_document_id,
                    page_number=page_number,
                )
            )
        else:
            values.append(
                FinancialValue(
                    original_text=match.group(0),
                    normalized_text=f"₹{num_str}{scale or ''}",
                    currency="INR",
                    amount=dec_str,
                    unit=unit,
                    condition=condition,
                    applicability=applicability,
                    is_uncertain=False,
                    normalization_reason=f"Normalized prefix '{prefix}' to '₹' based on unambiguous currency context",
                    source_document_id=source_document_id,
                    page_number=page_number,
                )
            )

    # 3. Percentages (distinguishing p.a., per month, GST, etc.)
    for match in PERCENT_RE.finditer(raw_text):
        suffix = (match.group("suffix") or "").strip().lower()
        unit = "percent"
        if "p.a" in suffix or "annum" in suffix:
            unit = "percent_per_annum"
        elif "month" in suffix or "p.m" in suffix:
            unit = "percent_per_month"
        elif "gst" in suffix:
            unit = "percent_gst"
        values.append(
            FinancialValue(
                original_text=match.group("raw").strip(),
                normalized_text=match.group("raw").strip(),
                amount=match.group("val"),
                unit=unit,
                applicability=applicability,
                is_uncertain=False,
                normalization_reason="Percentage rate extracted verbatim with explicit unit",
                source_document_id=source_document_id,
                page_number=page_number,
            )
        )

    # 4. T+N SLA windows (distinguishing business days vs calendar days vs unspecified days)
    for match in TAT_SLA_RE.finditer(raw_text):
        unit_raw = (match.group("unit") or "days").lower()
        if "business" in unit_raw or "working" in unit_raw:
            unit = "tat_business_days"
        elif "calendar" in unit_raw:
            unit = "tat_calendar_days"
        else:
            unit = "tat_days_unspecified"
        values.append(
            FinancialValue(
                original_text=match.group("raw").strip(),
                normalized_text=match.group("raw").strip(),
                amount=match.group("days"),
                unit=unit,
                applicability=applicability,
                is_uncertain=False,
                normalization_reason="T+N settlement SLA extracted with explicit day-type unit",
                source_document_id=source_document_id,
                page_number=page_number,
            )
        )

    return values
