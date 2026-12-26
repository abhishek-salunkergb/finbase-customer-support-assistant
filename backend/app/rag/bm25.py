"""Independent BM25 keyword retrieval with financial-domain tokenization and JSON persistence."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from rank_bm25 import BM25Okapi

from ..core.exceptions import ConfigurationError, ExternalServiceError
from ..core.logging import get_logger
from ..models.database import PolicyClauseORM

logger = get_logger(__name__)

BM25_INDEX_VERSION = "1.0"

# Preserves financial expressions:
# - T+2, T+5, T+1 (with or without spaces around '+')
# - ₹1,00,000 / I1,00,000 / I5,00,0 / 18% / 3.49% / 1.5L
# - Policy codes: SAV-OPS-401, CC-SEC-401, FB-POL-FDW-2026-V3, 2FA, 15G, 15H
# - Standard alphanumeric words
FINANCIAL_TOKEN_RE = re.compile(
    r"t\s*\+\s*\d+"
    r"|₹\d+(?:,\d+)*(?:\.\d+)?%?(?:[lcr]+(?:/mo)?)?"
    r"|i\d+(?:,\d+)+(?:\.\d+)?"
    r"|[a-z0-9]+(?:-[a-z0-9]+)+"
    r"|\d+(?:,\d+)*(?:\.\d+)?%"
    r"|\d+(?:,\d+)+(?:\.\d+)?"
    r"|\d+(?:,\d+)*(?:\.\d+)?(?:l|cr)\b"
    r"|\d+(?:\.\d+)+"
    r"|[a-z0-9]+",
    re.IGNORECASE,
)


def tokenize_financial_text(text: str) -> list[str]:
    """Tokenize text while preserving financial acronyms, SLA codes, percentages, and currency."""
    if not text:
        return []
    lowered = text.lower()
    raw_tokens = FINANCIAL_TOKEN_RE.findall(lowered)
    tokens: list[str] = []

    for tok in raw_tokens:
        # Normalize internal spaces in T + 2 -> t+2
        if tok.startswith("t") and "+" in tok:
            compact = re.sub(r"\s+", "", tok)
            tokens.append(compact)
            continue

        tokens.append(tok)

        # Also emit un-comma'd / symbol-free numeric variant for currency/numbers
        # so queries like "100000" or "₹1,00,000" or "1,00,000" all match seamlessly
        if re.match(r"^[₹in]?\d+(?:,\d+)+(?:\.\d+)?%?$", tok):
            stripped_currency = tok.lstrip("₹in")
            if stripped_currency and stripped_currency != tok:
                tokens.append(stripped_currency)
            no_commas = stripped_currency.replace(",", "")
            if no_commas and no_commas != stripped_currency:
                tokens.append(no_commas)
        elif tok.startswith("₹") and len(tok) > 1:
            tokens.append(tok[1:])

    return tokens


@dataclass
class _BM25CorpusRecord:
    clause_id: str
    tokens: list[str]
    metadata: dict[str, Any]


class BM25PolicyRetriever:
    """Independent BM25 keyword retriever with safe JSON persistence and metadata filtering."""

    def __init__(self, index_path: Path | None = None) -> None:
        self.index_path = index_path
        self._records: list[_BM25CorpusRecord] = []
        self._bm25: BM25Okapi | None = None
        self._corpus_sha256: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._bm25 is not None and len(self._records) > 0

    @property
    def documents_count(self) -> int:
        return len(self._records)

    @property
    def corpus_sha256(self) -> str | None:
        return self._corpus_sha256

    @staticmethod
    def _compute_corpus_hash(records: list[_BM25CorpusRecord]) -> str:
        hasher = hashlib.sha256()
        for rec in records:
            hasher.update(rec.clause_id.encode("utf-8"))
            hasher.update(b"|")
            hasher.update(" ".join(rec.tokens).encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def build_index(self, clauses: list[PolicyClauseORM], *, save: bool = True) -> dict[str, Any]:
        """Build BM25Okapi index from canonical clauses and optionally persist to JSON."""
        records: list[_BM25CorpusRecord] = []
        for cl in sorted(clauses, key=lambda c: c.clause_id):
            searchable = " ".join(
                part
                for part in (
                    cl.document.document_code,
                    f"Section {cl.section_number}",
                    cl.section_title,
                    cl.source_clause_ref or "",
                    cl.topic,
                    cl.normalized_text,
                    cl.original_text,
                )
                if part
            )
            tokens = tokenize_financial_text(searchable)
            conf_ids = json.loads(cl.conflict_ids_json or "[]")
            records.append(
                _BM25CorpusRecord(
                    clause_id=cl.clause_id,
                    tokens=tokens,
                    metadata={
                        "clause_id": cl.clause_id,
                        "document_id": cl.document_id,
                        "document_code": cl.document.document_code,
                        "document_title": cl.document.document_title,
                        "section_number": cl.section_number,
                        "section_title": cl.section_title,
                        "clause_type": cl.clause_type,
                        "page_number": cl.page_number,
                        "effective_date": cl.effective_date or "",
                        "is_uncertain": cl.is_uncertain,
                        "quality_status": cl.quality_status,
                        "has_conflict": bool(conf_ids),
                        "conflict_ids": conf_ids,
                    },
                )
            )

        if not records:
            raise ConfigurationError("Cannot build BM25 index from empty clause list.")

        self._records = records
        self._bm25 = BM25Okapi([r.tokens for r in records])
        self._corpus_sha256 = self._compute_corpus_hash(records)

        if save and self.index_path is not None:
            self.save_index()

        logger.info(
            "Built BM25 policy index",
            extra={
                "documents_count": len(records),
                "corpus_sha256": self._corpus_sha256[:12],
            },
        )
        return {
            "bm25_documents_count": len(records),
            "corpus_sha256": self._corpus_sha256,
        }

    def save_index(self) -> None:
        """Persist BM25 corpus tokens and metadata safely to JSON."""
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "index_version": BM25_INDEX_VERSION,
            "corpus_sha256": self._corpus_sha256,
            "documents_count": len(self._records),
            "records": [
                {
                    "clause_id": r.clause_id,
                    "tokens": r.tokens,
                    "metadata": r.metadata,
                }
                for r in self._records
            ],
        }
        self.index_path.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load_index(self) -> bool:
        """Load and integrity-check persisted BM25 index JSON if present."""
        if self.index_path is None or not self.index_path.exists():
            return False
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Corrupted BM25 index file: {exc}") from exc

        if payload.get("index_version") != BM25_INDEX_VERSION:
            raise ConfigurationError(
                f"BM25 index version mismatch: expected {BM25_INDEX_VERSION}, got {payload.get('index_version')}."
            )

        raw_records = payload.get("records", [])
        records = [
            _BM25CorpusRecord(
                clause_id=r["clause_id"],
                tokens=r["tokens"],
                metadata=r["metadata"],
            )
            for r in raw_records
        ]
        if len(records) != int(payload.get("documents_count", -1)):
            raise ConfigurationError("BM25 index record count failed integrity check.")

        computed_sha = self._compute_corpus_hash(records)
        if computed_sha != payload.get("corpus_sha256"):
            raise ConfigurationError("BM25 index checksum mismatch; rebuild required.")

        self._records = records
        self._bm25 = BM25Okapi([r.tokens for r in records])
        self._corpus_sha256 = computed_sha
        return True

    def _ensure_loaded(self) -> BM25Okapi:
        if self._bm25 is None:
            loaded = self.load_index()
            if not loaded or self._bm25 is None:
                raise ExternalServiceError(
                    "BM25 index is not initialized. Run POST /api/v1/knowledge/index first."
                )
        return self._bm25

    @staticmethod
    def _matches_filters(
        meta: dict[str, Any],
        *,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> bool:
        if document_filter and document_filter not in {
            meta.get("document_id"),
            meta.get("document_code"),
        }:
            return False
        if section_filter and meta.get("section_number") != section_filter:
            return False
        if clause_type_filter and meta.get("clause_type") != clause_type_filter:
            return False
        if effective_date_filter and meta.get("effective_date") != effective_date_filter:
            return False
        return True

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Score query against BM25 corpus with deterministic tie-breaking and metadata filtering."""
        bm25 = self._ensure_loaded()
        query_tokens = tokenize_financial_text(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        scored_candidates: list[tuple[float, str, dict[str, Any]]] = []
        for idx, raw_score in enumerate(scores):
            score_val = float(raw_score)
            if score_val <= 0.0:
                continue
            rec = self._records[idx]
            if not self._matches_filters(
                rec.metadata,
                document_filter=document_filter,
                section_filter=section_filter,
                clause_type_filter=clause_type_filter,
                effective_date_filter=effective_date_filter,
            ):
                continue
            scored_candidates.append((score_val, rec.clause_id, rec.metadata))

        scored_candidates.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for rank, (score_val, cid, meta) in enumerate(scored_candidates[:top_k], start=1):
            results.append(
                {
                    "clause_id": cid,
                    "bm25_score": score_val,
                    "bm25_rank": rank,
                    "metadata": meta,
                }
            )
        return results

    def health_check(self) -> dict[str, Any]:
        """Return BM25 index readiness summary without silently ignoring corruption."""
        if self._bm25 is not None:
            return {
                "status": "ok",
                "documents_count": len(self._records),
                "corpus_sha256": self._corpus_sha256,
            }
        if self.index_path and self.index_path.exists():
            try:
                loaded = self.load_index()
                return {
                    "status": "ok" if loaded else "not_initialized",
                    "documents_count": len(self._records),
                    "corpus_sha256": self._corpus_sha256,
                }
            except Exception as exc:
                return {"status": "error", "documents_count": 0, "error": str(exc)}
        return {"status": "not_initialized", "documents_count": 0}
