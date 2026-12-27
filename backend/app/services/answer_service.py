"""Grounded RAG answer generation using LangChain OpenAI and hybrid retrieval."""

from collections.abc import Iterator
import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..core.config import Settings
from ..core.exceptions import ConfigurationError, ExternalServiceError
from ..core.logging import get_logger
from ..rag.reranker import FusedCandidate
from ..schemas.chat import ChatRequest, ChatResponse, ChatStatus, SourceCitation
from ..schemas.knowledge import PolicyConflictRecord
from ..schemas.retrieval import (
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    RetrievedEvidenceItem,
)
from .retrieval_service import RetrievalService

logger = get_logger(__name__)

FINBASE_SYSTEM_PROMPT = """You are FinBase's AI-powered customer-support assistant.

You answer customer questions using only the supplied FinBase policy evidence.

Rules:

1. Answer using the retrieved policy context only.
2. Never invent interest rates, fees, penalties, eligibility criteria, transaction limits, or timelines.
3. Do not use general financial knowledge as a substitute for missing FinBase policy information.
4. Explain policies in simple language that customers can understand.
5. Keep answers direct and relevant to the question.
6. Preserve important conditions, exceptions, dates, and eligibility requirements.
7. Never silently choose between conflicting policy clauses.
8. If two policy sources disagree, clearly explain that the policy documents contain conflicting information.
9. If a relevant financial value is corrupted or quarantined, never guess its intended amount.
10. If a required policy section is missing, disclose that the available documentation does not establish the answer.
11. If the supplied evidence does not answer the question, clearly state that the information is unavailable in the current policy documents.
12. Do not claim that an action has been completed. You are an information assistant, not a banking transaction system.
13. Never ask customers for passwords, OTPs, PINs, or full card details.
14. Do not provide personalized investment recommendations.

Answer in a helpful and professional customer-support tone. Do not fabricate citations; cite only policy codes, section numbers, and page numbers present in the supplied evidence."""

_ABSTENTION_PHRASES: tuple[str, ...] = (
    "unavailable in the current policy documents",
    "not available in the current policy documents",
    "does not contain information",
    "do not contain information",
    "does not establish",
    "no policy evidence",
    "insufficient evidence",
)

_SCOPE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
        "which", "who", "whom", "whose", "why", "how", "can", "could", "would", "should",
        "does", "did", "are", "was", "were", "will", "shall", "has", "have", "had",
        "about", "into", "over", "under", "latest", "current", "all", "any", "both",
        "between", "finbase", "policy", "policies", "please", "tell", "explain", "show",
        "include", "including", "won", "win",
    }
)


_CROSS_DOC_CUES: tuple[str, ...] = (
    "compare",
    "versus",
    " vs ",
    " vs.",
    "difference between",
    "across finbase",
    "across all",
)

_TITLE_GENERIC_WORDS: frozenset[str] = frozenset(
    {
        "finbase",
        "master",
        "guidelines",
        "comprehensive",
        "handbook",
        "cardholder",
        "agreement",
        "operational",
        "operations",
        "manual",
        "policy",
        "policies",
        "document",
        "sop",
        "digital",
        "banking",
        "accounts",
        "account",
        "products",
        "verification",
        "and",
        "the",
        "for",
    }
)

_CONFLICT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
        "which", "who", "how", "can", "are", "was", "were", "will", "has", "have",
        "is", "or", "if", "in", "on", "to", "of", "at", "by", "as", "an", "do", "no", "it",
        "finbase", "policy", "policies", "section", "sections", "page", "pages",
        "states", "state", "whereas", "faq", "faqs", "entries", "occurrences",
        "manual", "standard", "guidelines", "instead", "without", "mentioning",
        "covers", "cover", "under", "within", "about", "into", "first", "beyond",
        "additionally", "explicitly", "specifies", "narrower", "different", "extra",
        "day", "days", "month", "months", "year", "calendar", "business", "prior",
        "completing", "personal", "loan", "loans", "credit", "card", "cards",
        "fixed", "deposit", "deposits", "savings", "account", "accounts", "bank",
        "upi", "atm", "master", "matrix", "schedule", "scenario", "items", "mis-cite",
        "attributed", "attribute", "preceding", "previous", "starting", "reduced",
        "applicable", "total", "all", "only", "both", "even", "note",
    }
)


def _extract_doc_focus_ids(
    question: str,
    results: list[RetrievedEvidenceItem],
) -> set[str]:
    """Infer target document_id(s) when a question explicitly specifies product subject(s)."""
    q_lower = f" {question.lower()} "
    if any(cue in q_lower for cue in _CROSS_DOC_CUES):
        return set()

    # Check if the question literally references a clause code prefix (e.g. CC-SEC-404, SAV-OPS-403).
    q_codes = set(re.findall(r"\b[a-z]{2,4}-[a-z]{2,4}-\d{3}\b", q_lower))
    doc_titles: dict[str, str] = {}
    code_matched_docs: set[str] = set()
    for item in results:
        doc_titles[item.document_id] = item.document_title
        item_text_lower = item.original_text.lower()
        if any(code in item_text_lower for code in q_codes):
            code_matched_docs.add(item.document_id)

    matched_docs: set[str] = set(code_matched_docs)
    for doc_id, title in doc_titles.items():
        subject_words = [
            w
            for w in re.findall(r"[a-z]+", title.lower())
            if len(w) >= 3 and w not in _TITLE_GENERIC_WORDS
        ]
        # Require either a consecutive two-word title phrase (e.g., "fixed deposit", "credit card",
        # "personal loan"), its natural initialism (e.g., "fd" for Fixed Deposits), or an
        # unambiguous distinctive single subject word from the title.
        phrase_hit = any(
            bool(
                re.search(
                    rf"\b{re.escape(subject_words[i].rstrip('s'))}s?\s+"
                    rf"{re.escape(subject_words[i + 1].rstrip('s'))}s?\b",
                    q_lower,
                )
            )
            or bool(
                re.search(
                    rf"\b{re.escape(subject_words[i][0] + subject_words[i + 1][0])}s?\b",
                    q_lower,
                )
            )
            for i in range(len(subject_words) - 1)
        )
        single_hit = any(
            w in {"upi", "savings", "kyc", "wealth", "refund", "settlement"}
            and re.search(rf"\b{re.escape(w.rstrip('s'))}s?\b", q_lower)
            for w in subject_words
        )
        if phrase_hit or single_hit:
            matched_docs.add(doc_id)

    return matched_docs if len(matched_docs) == 1 else set()


def _is_conflict_relevant_to_question(
    question: str,
    conflict: PolicyConflictRecord,
) -> bool:
    """Return True when the question directly asks about terms involved in this conflict."""
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9%+.-]{2,}", question.lower())
        if tok not in _CONFLICT_STOPWORDS and not tok.isdigit()
    }
    if not q_tokens:
        return False
    conflict_text = (
        f"{conflict.conflict_description} "
        f"{' '.join(conflict.conflicting_values)}"
    ).lower()
    c_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9%+.-]{2,}", conflict_text)
        if tok not in _CONFLICT_STOPWORDS and not tok.isdigit()
    }
    return bool(q_tokens & c_tokens)


def _filter_focused_evidence(
    question: str,
    retrieval_response: RetrievalSearchResponse,
) -> RetrievalSearchResponse:
    """Narrow results to explicitly targeted product document(s) and relevant conflicts."""
    results = list(retrieval_response.results)
    if not results:
        return retrieval_response

    focused_doc_ids = _extract_doc_focus_ids(question, results)
    if focused_doc_ids:
        focused = [item for item in results if item.document_id in focused_doc_ids]
        if focused:
            results = focused

    cleaned_results: list[RetrievedEvidenceItem] = []
    for item in results:
        relevant_conflicts = [
            conf
            for conf in item.conflicts
            if _is_conflict_relevant_to_question(question, conf)
        ]
        # Drop pure conflict_expansion items whose conflict was filtered out as off-topic.
        if (
            "conflict_expansion" in item.retrieval_methods
            and len(item.retrieval_methods) == 1
            and not relevant_conflicts
        ):
            continue
        if len(relevant_conflicts) != len(item.conflicts):
            item = item.model_copy(
                update={
                    "conflicts": relevant_conflicts,
                    "has_unresolved_conflict": bool(relevant_conflicts),
                    "conflict_ids": [c.conflict_id for c in relevant_conflicts],
                }
            )
        cleaned_results.append(item)

    new_meta = retrieval_response.metadata.model_copy(
        update={
            "has_any_conflict": any(item.has_unresolved_conflict for item in cleaned_results),
            "has_any_uncertainty": any(item.is_uncertain for item in cleaned_results),
        }
    )
    return retrieval_response.model_copy(
        update={"results": cleaned_results, "metadata": new_meta}
    )


def is_out_of_scope_retrieval(
    question: str,
    retrieval_response: RetrievalSearchResponse,
) -> bool:
    """Detect clearly off-topic queries before displaying unrelated sources or safety warnings."""
    results = retrieval_response.results
    if not results:
        return True
    if retrieval_response.metadata.missing_section_warnings:
        return False
    if any("quarantined_lookup" in item.retrieval_methods for item in results):
        return False

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", question.lower())
        if tok not in _SCOPE_STOPWORDS
    }
    corpus_tokens: set[str] = set()
    for item in results:
        corpus_tokens.update(
            re.findall(
                r"[a-z0-9]{3,}",
                f"{item.document_title} {item.section_title} {item.normalized_text}".lower(),
            )
        )

    overlap = q_tokens & corpus_tokens
    max_dense = max((item.dense_score or 0.0) for item in results)
    max_bm25 = max((item.bm25_score or 0.0) for item in results)

    if not overlap and max_dense < 0.62 and max_bm25 < 6.0:
        return True
    if max_dense < 0.52 and max_bm25 < 3.5:
        return True
    return False


def build_openai_chat_model(settings: Settings) -> ChatOpenAI:
    """Create a LangChain ChatOpenAI client from Settings cleanly."""
    api_key = settings.resolved_openai_api_key
    if not api_key:
        raise ConfigurationError(
            "OpenAI API key is not configured. Set OPENAI_API_KEY in your environment."
        )
    return ChatOpenAI(
        model=settings.OPENAI_MODEL,
        api_key=api_key,
        temperature=settings.OPENAI_TEMPERATURE,
        timeout=settings.OPENAI_TIMEOUT_SECONDS,
        max_retries=settings.OPENAI_MAX_RETRIES,
    )


def extract_message_text(message: BaseMessage | Any, *, strip: bool = True) -> str:
    """Extract plain text from a LangChain AI message or streaming chunk."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip() if strip else content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        joined = (
            "\n".join(p.strip() for p in parts if p and p.strip()).strip()
            if strip
            else "".join(parts)
        )
        return joined
    raw = str(content)
    return raw.strip() if strip else raw


def _truncate_excerpt(text: str, max_chars: int = 280) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}..."


_FOLLOW_UP_BLOCK_RE = re.compile(
    r"\n+(?:#{1,4}\s*)?\*{0,2}FOLLOW[_\s-]+UP[_\s-]+SUGGESTIONS:?\*{0,2}\s*\n([\s\S]*)$",
    re.IGNORECASE,
)

_DISCOVERY_FALLBACK_QUESTIONS: tuple[str, ...] = (
    "What are the standard daily UPI transaction limits?",
    "What is the minimum eligibility for a FinBase personal loan?",
    "What documents are accepted for FinBase KYC verification?",
    "How much interest do senior citizens earn on fixed deposits?",
)


def parse_answer_and_suggestions(raw_text: str) -> tuple[str, list[str]]:
    """Strip any trailing FOLLOW_UP_SUGGESTIONS block from raw LLM output cleanly."""
    match = _FOLLOW_UP_BLOCK_RE.search(raw_text)
    if not match:
        return raw_text.strip(), []

    clean_answer = raw_text[: match.start()].rstrip()
    clean_answer = re.sub(r"\n+---+\s*$", "", clean_answer).rstrip()

    suggestions: list[str] = []
    for raw_line in match.group(1).splitlines():
        cleaned = raw_line.strip()
        cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", cleaned).strip()
        cleaned = cleaned.strip("\"'`*_ ")
        if not cleaned or len(cleaned) < 10 or len(cleaned) > 140:
            continue
        if not cleaned.endswith("?"):
            cleaned = f"{cleaned.rstrip('.')}?"
        suggestions.append(cleaned)

    return clean_answer, suggestions


def _clean_section_label(section_title: str) -> str:
    cleaned = re.sub(r"\(Items\s+\d+\s*-\s*\d+\)", "", section_title, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:")
    return cleaned


def build_follow_up_suggestions(
    question: str,
    retrieval_response: RetrievalSearchResponse,
    conflicts: list[PolicyConflictRecord],
    llm_suggestions: list[str] | None = None,
    conversation_context: list[str] | None = None,
) -> list[str]:
    """Return 3 context-relevant follow-up questions grounded strictly in retrieved policy sections."""
    normalized_asked = re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.!")
    selected: list[str] = []
    seen_norm: set[str] = {normalized_asked}
    for prior_q in conversation_context or []:
        cleaned_prior = re.sub(r"\s+", " ", prior_q.strip().lower()).rstrip("?.!")
        if cleaned_prior:
            seen_norm.add(cleaned_prior)

    def _add(candidate: str) -> bool:
        text = re.sub(r"\s+", " ", candidate).strip()
        if not text:
            return False
        if not text.endswith("?"):
            text = f"{text.rstrip('.')}?"
        norm = text.lower().rstrip("?.!")
        if norm in seen_norm or len(text) < 10:
            return False
        seen_norm.add(norm)
        selected.append(text)
        return len(selected) >= 3

    for item_q in llm_suggestions or []:
        if _add(item_q):
            return selected

    for conf in conflicts:
        secs = ", ".join(conf.source_sections[:2])
        if secs:
            if _add(f"Why do Sections {secs} conflict in {conf.document_id}, and what are both stated terms?"):
                return selected

    for missing in retrieval_response.metadata.missing_section_warnings:
        if _add(
            f"What related policy terms are covered in {missing.document_code} outside Section {missing.section_number}?"
        ):
            return selected

    seen_sections: set[tuple[str, str]] = set()
    for item in retrieval_response.results:
        sec_key = (item.document_code, item.section_number)
        if sec_key in seen_sections:
            continue
        seen_sections.add(sec_key)
        clean_title = _clean_section_label(item.section_title)
        if clean_title and "faq directory" not in clean_title.lower():
            if _add(f"What conditions or exceptions apply to {clean_title} in {item.document_code}?"):
                return selected
        else:
            if _add(f"What key limits or requirements are defined in {item.document_title} ({item.document_code})?"):
                return selected

    for item in retrieval_response.results:
        if _add(f"Are there any fees, exceptions, or waiting periods under {item.document_title}?"):
            return selected

    for fallback_q in _DISCOVERY_FALLBACK_QUESTIONS:
        if _add(fallback_q):
            return selected

    return selected[:3]


def build_citations(
    evidence_items: list[RetrievedEvidenceItem],
    *,
    number_offset: int = 1,
) -> list[SourceCitation]:
    """Construct traceable citations strictly from retrieved policy clauses."""
    citations: list[SourceCitation] = []
    seen_ids: set[str] = set()
    for item in evidence_items:
        if item.clause_id in seen_ids:
            continue
        seen_ids.add(item.clause_id)
        citations.append(
            SourceCitation(
                citation_number=number_offset + len(citations),
                document_name=item.document_title,
                document_code=item.document_code,
                section_number=item.section_number,
                section_title=item.section_title,
                page_number=item.page_number,
                clause_id=item.clause_id,
                excerpt=_truncate_excerpt(item.original_text, max_chars=420),
                effective_date=item.effective_date,
                retrieval_methods=list(item.retrieval_methods),
                is_uncertain=item.is_uncertain,
            )
        )
    return citations


_INLINE_CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def select_and_renumber_citations(
    answer_text: str,
    evidence_items: list[RetrievedEvidenceItem],
) -> tuple[str, list[SourceCitation]]:
    """Keep only cited/safety-critical sources and align [1], [2] markers 1-to-1 with citations."""
    if not evidence_items:
        return answer_text, []

    referenced_nums: list[int] = []
    for match in _INLINE_CITE_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if 1 <= num <= len(evidence_items) and num not in referenced_nums:
                referenced_nums.append(num)

    # Preserve all citations cleanly when no inline [n] markers were emitted (e.g., mocked tests).
    if not referenced_nums:
        return answer_text, build_citations(evidence_items)

    keep_indices: list[int] = list(referenced_nums)
    # Preserve quarantined numerals and contradicting siblings for conflicts already represented
    # in cited clauses, without attaching unrelated uncited clauses from the same document.
    cited_conflict_ids = {
        conf_id
        for i in referenced_nums
        for conf_id in evidence_items[i - 1].conflict_ids
    }
    for idx, item in enumerate(evidence_items, start=1):
        if idx in keep_indices:
            continue
        is_quarantined_match = "quarantined_lookup" in item.retrieval_methods or any(
            fv.is_uncertain and fv.amount is None for fv in item.financial_values
        )
        is_cited_conflict_sibling = bool(set(item.conflict_ids) & cited_conflict_ids)
        if is_quarantined_match or is_cited_conflict_sibling:
            keep_indices.append(idx)

    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices, start=1)}
    selected_items = [evidence_items[old_idx - 1] for old_idx in keep_indices]

    def _remap(match: re.Match[str]) -> str:
        remapped_parts: list[str] = []
        for raw_num in match.group(1).split(","):
            old_num = int(raw_num.strip())
            if old_num in old_to_new:
                remapped_parts.append(f"[{old_to_new[old_num]}]")
        return "".join(remapped_parts) if remapped_parts else match.group(0)

    remapped_answer = _INLINE_CITE_RE.sub(_remap, answer_text)
    return remapped_answer, build_citations(selected_items)


def collect_conflicts_and_warnings(
    retrieval_response: RetrievalSearchResponse,
) -> tuple[list[PolicyConflictRecord], list[str]]:
    """Aggregate unique conflicts and clear safety warnings from validated retrieval results."""
    conflicts: list[PolicyConflictRecord] = []
    seen_conflict_ids: set[str] = set()
    warnings: list[str] = []
    seen_warnings: set[str] = set()

    def _add_warning(msg: str) -> None:
        if msg not in seen_warnings:
            seen_warnings.add(msg)
            warnings.append(msg)

    for missing in retrieval_response.metadata.missing_section_warnings:
        _add_warning(missing.reason)

    for item in retrieval_response.results:
        for conf in item.conflicts:
            if conf.conflict_id not in seen_conflict_ids:
                seen_conflict_ids.add(conf.conflict_id)
                conflicts.append(conf)
                _add_warning(
                    f"Unresolved policy conflict ({conf.conflict_id}) in {conf.document_id} "
                    f"across Sections {', '.join(conf.source_sections)}: {conf.conflict_description}"
                )

        has_quarantined_fv = False
        for fv in item.financial_values:
            if fv.is_uncertain and fv.amount is None:
                has_quarantined_fv = True
                _add_warning(
                    f"Quarantined financial value '{fv.original_value}' in {item.document_code} "
                    f"Section {item.section_number} (page {item.page_number}, {item.clause_id}) "
                    "cannot be verified numerically and must not be guessed."
                )

        if item.is_uncertain and not has_quarantined_fv:
            _add_warning(
                f"Source structure uncertainty on {item.document_code} Section {item.section_number} "
                f"(page {item.page_number}, {item.clause_id}): verified original text preserved."
            )

    return conflicts, warnings


def format_policy_context(
    retrieval_response: RetrievalSearchResponse,
    conflicts: list[PolicyConflictRecord],
    warnings: list[str],
) -> str:
    """Format retrieved evidence, conflicts, and safety warnings into a structured prompt context."""
    blocks: list[str] = ["SUPPLIED FINBASE POLICY EVIDENCE:"]

    for idx, item in enumerate(retrieval_response.results, start=1):
        quarantined_notes = [
            f"{fv.original_value} (QUARANTINED/UNCERTAIN, numeric amount withheld)"
            for fv in item.financial_values
            if fv.is_uncertain and fv.amount is None
        ]
        lines = [
            f"[SOURCE {idx}] Clause ID: {item.clause_id}",
            f"Document: {item.document_title} ({item.document_code})",
            f"Section: {item.section_number} - {item.section_title} | Page: {item.page_number} | Effective Date: {item.effective_date or 'Unspecified'}",
            f"Retrieval Methods: {', '.join(item.retrieval_methods)} | Quality Status: {item.quality_status} | Uncertain: {item.is_uncertain}",
        ]
        if quarantined_notes:
            lines.append(f"Quarantined Values: {'; '.join(quarantined_notes)}")
        if item.conflict_ids:
            lines.append(f"Associated Conflicts: {', '.join(item.conflict_ids)}")
        lines.append(f"Policy Text (Original): {item.original_text}")
        if item.normalized_text != item.original_text:
            lines.append(f"Policy Text (Normalized Currency): {item.normalized_text}")
        blocks.append("\n".join(lines))

    if conflicts:
        conflict_lines = ["UNRESOLVED POLICY CONFLICTS (YOU MUST DISCLOSE BOTH SIDES WITHOUT CHOOSING ONE):"]
        for conf in conflicts:
            conflict_lines.append(
                f"- {conf.conflict_id} (Sections {', '.join(conf.source_sections)}, "
                f"Pages {conf.source_pages}): {conf.conflict_description} "
                f"| Conflicting Values: {' vs '.join(conf.conflicting_values)}"
            )
        blocks.append("\n".join(conflict_lines))

    if warnings:
        warning_lines = ["POLICY SAFETY & MISSING SECTION WARNINGS:"]
        warning_lines.extend(f"- {w}" for w in warnings)
        blocks.append("\n".join(warning_lines))

    return "\n\n".join(blocks)


def determine_response_status(
    retrieval_response: RetrievalSearchResponse,
    conflicts: list[PolicyConflictRecord],
    answer_text: str,
    *,
    cited_items: list[RetrievedEvidenceItem] | None = None,
) -> ChatStatus:
    """Determine structured response status deterministically from validation state and answer."""
    results = retrieval_response.results
    if not results:
        return "insufficient_evidence"

    has_quarantined_numeral = any(
        fv.is_uncertain and fv.amount is None
        for item in results
        for fv in item.financial_values
    )
    if has_quarantined_numeral:
        return "uncertain_information"

    if conflicts:
        return "policy_conflict"

    answer_lower = answer_text.lower()
    has_abstention_language = any(phrase in answer_lower for phrase in _ABSTENTION_PHRASES)

    # Only escalate for table-structure uncertainty when the answer actually relied on/cited
    # the uncertain clause (avoid polluting well-supported answers from unrelated tail clauses).
    relevance_pool = cited_items if cited_items is not None else results
    has_cited_structure_uncertainty = any(item.is_uncertain for item in relevance_pool)

    if (
        retrieval_response.metadata.missing_section_warnings
        or has_cited_structure_uncertainty
    ):
        return "partially_answered"

    if has_abstention_language:
        # Distinguish full out-of-scope abstentions from compound questions that answered part
        # of the query and disclosed missing details for a secondary clause.
        has_substantive_facts = (
            len(answer_text.strip()) >= 280
            and (
                "\n* " in answer_text
                or "\n- " in answer_text
                or "\n1. " in answer_text
                or "### " in answer_text
            )
        )
        return "partially_answered" if has_substantive_facts else "insufficient_evidence"

    return "answered"


class AnswerService:
    """Coordinates policy retrieval with grounded LangChain OpenAI answer generation."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        settings: Settings,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.settings = settings
        self._chat_model = chat_model

    def _get_chat_model(self) -> BaseChatModel:
        if self._chat_model is not None:
            return self._chat_model
        # Build and cache lazily so app startup succeeds cleanly before an API key is configured.
        self._chat_model = build_openai_chat_model(self.settings)
        return self._chat_model

    def _retrieve_context(
        self,
        request: ChatRequest,
    ) -> tuple[RetrievalSearchResponse, list[PolicyConflictRecord], list[str], bool]:
        retrieval_response = self.retrieval_service.search(
            RetrievalSearchRequest(
                query=request.question,
                top_k=request.top_k,
            )
        )
        if not retrieval_response.results:
            conflicts, warnings = collect_conflicts_and_warnings(retrieval_response)
            return retrieval_response, conflicts, warnings, False

        if is_out_of_scope_retrieval(request.question, retrieval_response):
            clean_meta = retrieval_response.metadata.model_copy(
                update={
                    "has_any_conflict": False,
                    "has_any_uncertainty": False,
                    "missing_section_warnings": [],
                }
            )
            clean_resp = retrieval_response.model_copy(
                update={"results": [], "metadata": clean_meta}
            )
            return clean_resp, [], [], True

        retrieval_response = _filter_focused_evidence(request.question, retrieval_response)
        retrieval_response = self._expand_section_completeness(request, retrieval_response)
        retrieval_response = _filter_focused_evidence(request.question, retrieval_response)
        conflicts, warnings = collect_conflicts_and_warnings(retrieval_response)
        return retrieval_response, conflicts, warnings, False

    def _expand_section_completeness(
        self,
        request: ChatRequest,
        retrieval_response: RetrievalSearchResponse,
    ) -> RetrievalSearchResponse:
        """Complete multi-clause rules and multi-row tables within matched primary documents."""
        validator = getattr(self.retrieval_service, "validator", None)
        hybrid_retriever = getattr(self.retrieval_service, "hybrid_retriever", None)
        if validator is None or hybrid_retriever is None or not retrieval_response.results:
            return retrieval_response

        items = list(retrieval_response.results)
        present_ids = {item.clause_id for item in items}
        primary_doc_ids = {item.document_id for item in items[:3]}
        existing_conflicts_map = {c.conflict_id: c for item in items for c in item.conflicts}
        existing_conflict_ids = set(existing_conflicts_map.keys())

        # Pull same-document matches from ranks 6..10 (avoids unrelated cross-document noise).
        wider = hybrid_retriever.search(
            request.question,
            top_k=max(request.top_k, 10),
            dense_top_k=self.settings.DENSE_TOP_K,
            bm25_top_k=self.settings.BM25_TOP_K,
            rrf_k=self.settings.RRF_K,
        )
        extra_ids = [c.clause_id for c in wider.candidates if c.clause_id not in present_ids]
        if extra_ids:
            extra_map = validator.policy_db.get_clauses_by_ids(extra_ids)
            for cand in wider.candidates:
                if len(items) >= 14 or cand.clause_id in present_ids:
                    continue
                cl = extra_map.get(cand.clause_id)
                if cl is None or cl.document_id not in primary_doc_ids:
                    continue
                cl_conflicts = json.loads(cl.conflict_ids_json or "[]")
                if cl_conflicts and not any(cid in existing_conflict_ids for cid in cl_conflicts):
                    continue
                if cl.is_uncertain and not validator._matches_quarantined_topic(
                    request.question.lower(), cl
                ):
                    continue
                present_ids.add(cl.clause_id)
                items.append(validator._to_evidence_item(cand, cl, existing_conflicts_map))

        # Complete matched non-FAQ policy sections (e.g., all 5 FD table rows or PL eligibility criteria).
        target_sections: list[tuple[str, str]] = []
        for item in items:
            if "faq" in item.section_title.lower():
                continue
            key = (item.document_id, item.section_number)
            if key not in target_sections:
                target_sections.append(key)
            if len(target_sections) >= 4:
                break

        for doc_id, sec_num in target_sections:
            if len(items) >= 16:
                break
            sec_clauses = validator.policy_db.get_canonical_clauses(
                document_id=doc_id,
                section_number=sec_num,
            )
            if not (1 < len(sec_clauses) <= 10):
                continue
            for cl in sec_clauses:
                if len(items) >= 16:
                    break
                if cl.clause_id in present_ids:
                    continue
                cl_conflicts = json.loads(cl.conflict_ids_json or "[]")
                if cl_conflicts and not any(cid in existing_conflict_ids for cid in cl_conflicts):
                    continue
                if cl.is_uncertain:
                    continue
                present_ids.add(cl.clause_id)
                items.append(
                    validator._to_evidence_item(
                        FusedCandidate(
                            clause_id=cl.clause_id,
                            rrf_score=0.0,
                            retrieval_methods=["section_expansion"],
                        ),
                        cl,
                        existing_conflicts_map,
                    )
                )

        return retrieval_response.model_copy(update={"results": items})

    def _build_human_prompt(
        self,
        request: ChatRequest,
        retrieval_response: RetrievalSearchResponse,
        conflicts: list[PolicyConflictRecord],
        warnings: list[str],
    ) -> str:
        context_text = format_policy_context(retrieval_response, conflicts, warnings)
        history_block = ""
        if request.conversation_context:
            recent = "\n".join(f"- {q}" for q in request.conversation_context[-5:] if q.strip())
            if recent:
                history_block = f"\nRECENT CONVERSATION QUESTIONS:\n{recent}\n"

        return (
            f"{context_text}\n"
            f"{history_block}\n"
            f"CUSTOMER QUESTION:\n{request.question}\n\n"
            "Response quality, citation & follow-up instructions:\n"
            "- Directly answer every part of the question using the supplied evidence, covering every requested "
            "attribute, tenure bucket, threshold, fee, exception, and qualification present in the sources.\n"
            "- Do not assume two distinct scenarios share identical numerical limits or durations unless the policy "
            "text explicitly states they apply to both; state accurately what applies to each scenario.\n"
            "- Format the answer in clean, readable Markdown (concise overview, short headings, bullet/numbered lists, "
            "or a compact Markdown table when comparing tiers or tenure slabs) and **bold** key amounts, percentages, and timelines.\n"
            "- Cite supporting evidence inline using separate single brackets like [1][2] corresponding to `[SOURCE n]` "
            "(never combine numbers like [1, 2], never invent citation numbers, never include raw internal clause IDs in prose, "
            "and do NOT append a trailing 'References' or 'Sources' section because Sources are rendered separately below).\n"
            "- If any part of the question is missing from the supplied sources, explicitly state what is not established.\n"
            "- If two sources conflict or a value is quarantined/uncertain, disclose it clearly without guessing.\n"
            "- At the very end, output `FOLLOW_UP_SUGGESTIONS:` followed by exactly 3 distinct, concise follow-up questions "
            "(`- ...`) grounded in the retrieved context and conversation history.\n"
        )

    def _empty_evidence_response(
        self,
        request: ChatRequest,
        retrieval_response: RetrievalSearchResponse,
        conflicts: list[PolicyConflictRecord],
        warnings: list[str],
        *,
        out_of_scope: bool = False,
    ) -> ChatResponse:
        if out_of_scope:
            abstention = (
                "I can only answer questions about FinBase's banking products and official policies "
                "(Fixed Deposits, UPI & Payments, Credit Cards, Savings Accounts, Personal Loans, and KYC/Security). "
                "Your question falls outside FinBase policy documentation."
            )
        elif warnings:
            abstention = (
                "The requested policy information is missing or unavailable in the supplied "
                "FinBase policy documents."
            )
        else:
            abstention = (
                "I could not find relevant policy clauses in the supplied FinBase documents "
                "to answer your question. Please contact FinBase support for further assistance."
            )
        suggestions = build_follow_up_suggestions(
            request.question,
            retrieval_response,
            conflicts,
            conversation_context=request.conversation_context,
        )
        return ChatResponse(
            question=request.question,
            answer=abstention,
            status="insufficient_evidence",
            citations=[],
            warnings=warnings,
            conflicts=conflicts,
            follow_up_suggestions=suggestions,
            model=self.settings.OPENAI_MODEL,
            retrieval_metadata=retrieval_response.metadata,
        )

    def _finalize_response(
        self,
        request: ChatRequest,
        raw_answer_text: str,
        retrieval_response: RetrievalSearchResponse,
        conflicts: list[PolicyConflictRecord],
        warnings: list[str],
    ) -> ChatResponse:
        answer_text, llm_suggestions = parse_answer_and_suggestions(raw_answer_text)
        if not answer_text:
            raise ExternalServiceError(
                "OpenAI returned an empty response.",
                details={"model": self.settings.OPENAI_MODEL},
            )

        clean_answer, citations = select_and_renumber_citations(
            answer_text,
            retrieval_response.results,
        )
        cited_clause_ids = {c.clause_id for c in citations}
        cited_items = [
            item for item in retrieval_response.results if item.clause_id in cited_clause_ids
        ]
        status = determine_response_status(
            retrieval_response,
            conflicts,
            clean_answer,
            cited_items=cited_items,
        )
        if status == "insufficient_evidence":
            citations = []
        suggestions = build_follow_up_suggestions(
            request.question,
            retrieval_response,
            conflicts,
            llm_suggestions=llm_suggestions,
            conversation_context=request.conversation_context,
        )
        return ChatResponse(
            question=request.question,
            answer=clean_answer,
            status=status,
            citations=citations,
            warnings=warnings,
            conflicts=conflicts,
            follow_up_suggestions=suggestions,
            model=self.settings.OPENAI_MODEL,
            retrieval_metadata=retrieval_response.metadata,
        )

    def generate_answer(self, request: ChatRequest) -> ChatResponse:
        """Retrieve FinBase policy context and generate a grounded customer answer."""
        retrieval_response, conflicts, warnings, out_of_scope = self._retrieve_context(request)
        if not retrieval_response.results:
            return self._empty_evidence_response(
                request,
                retrieval_response,
                conflicts,
                warnings,
                out_of_scope=out_of_scope,
            )

        llm = self._get_chat_model()
        human_prompt = self._build_human_prompt(request, retrieval_response, conflicts, warnings)

        try:
            ai_message = llm.invoke(
                [
                    SystemMessage(content=FINBASE_SYSTEM_PROMPT),
                    HumanMessage(content=human_prompt),
                ]
            )
        except Exception as exc:
            logger.error(
                "OpenAI answer generation failed",
                extra={"model": self.settings.OPENAI_MODEL, "error_type": type(exc).__name__},
            )
            raise ExternalServiceError(
                "Unable to generate a response from OpenAI at this time. Please retry shortly.",
                details={"model": self.settings.OPENAI_MODEL, "error_type": type(exc).__name__},
            ) from exc

        raw_answer_text = extract_message_text(ai_message)
        return self._finalize_response(
            request, raw_answer_text, retrieval_response, conflicts, warnings
        )

    def prepare_stream(self, request: ChatRequest) -> Iterator[str]:
        """Validate LLM configuration and retrieval upfront, then return an SSE token iterator."""
        retrieval_response, conflicts, warnings, out_of_scope = self._retrieve_context(request)
        if not retrieval_response.results:
            empty_resp = self._empty_evidence_response(
                request,
                retrieval_response,
                conflicts,
                warnings,
                out_of_scope=out_of_scope,
            )

            def _empty_stream() -> Iterator[str]:
                yield f"event: token\ndata: {json.dumps({'delta': empty_resp.answer}, ensure_ascii=False)}\n\n"
                yield f"event: done\ndata: {empty_resp.model_dump_json()}\n\n"

            return _empty_stream()

        llm = self._get_chat_model()
        human_prompt = self._build_human_prompt(request, retrieval_response, conflicts, warnings)
        follow_marker_re = re.compile(
            r"\n+(?:#{1,4}\s*)?(?:---+\s*\n+)?\*{0,2}FOLLOW",
            re.IGNORECASE,
        )

        def _event_stream() -> Iterator[str]:
            raw_parts: list[str] = []
            emitted_len = 0
            holdback_chars = 48
            saw_followup_marker = False

            try:
                for chunk in llm.stream(
                    [
                        SystemMessage(content=FINBASE_SYSTEM_PROMPT),
                        HumanMessage(content=human_prompt),
                    ]
                ):
                    piece = extract_message_text(chunk, strip=False)
                    if not piece:
                        continue
                    raw_parts.append(piece)
                    if saw_followup_marker:
                        continue

                    joined = "".join(raw_parts)
                    marker_match = follow_marker_re.search(joined)
                    if marker_match:
                        safe_limit = marker_match.start()
                        saw_followup_marker = True
                    else:
                        safe_limit = max(emitted_len, len(joined) - holdback_chars)

                    if safe_limit > emitted_len:
                        delta = joined[emitted_len:safe_limit]
                        emitted_len = safe_limit
                        yield f"event: token\ndata: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"

                full_raw = "".join(raw_parts)
                final_resp = self._finalize_response(
                    request, full_raw, retrieval_response, conflicts, warnings
                )
                if not saw_followup_marker and len(final_resp.answer) > emitted_len:
                    tail = final_resp.answer[emitted_len:]
                    if tail:
                        yield f"event: token\ndata: {json.dumps({'delta': tail}, ensure_ascii=False)}\n\n"
                yield f"event: done\ndata: {final_resp.model_dump_json()}\n\n"
            except Exception as exc:
                logger.error(
                    "OpenAI streaming generation failed",
                    extra={"model": self.settings.OPENAI_MODEL, "error_type": type(exc).__name__},
                )
                err_payload = {
                    "error_code": "EXTERNAL_SERVICE_ERROR",
                    "message": "Unable to generate a response from OpenAI at this time. Please retry shortly.",
                }
                yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

        return _event_stream()
