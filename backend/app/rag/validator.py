"""Policy-aware evidence validation: conflict preservation, uncertainty, and missing sections."""

import json
import re

from ..models.database import PolicyClauseORM
from ..repositories.policy_db import PolicyDatabaseRepository
from ..schemas.knowledge import FinancialValueRecord, PolicyConflictRecord
from ..schemas.retrieval import MissingSectionWarning, RetrievedEvidenceItem
from .reranker import FusedCandidate

# Domain-specific keyword cues that indicate a query may target one of the 6 missing TOC sections.
# Never fabricates content; only surfaces explicit MissingSectionWarning from SQLite audit records.
MISSING_SECTION_HINTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("FB-POL-FDW-2026-V3", "21"): (
        "fd rate matrix",
        "master fixed deposit interest rate matrix",
        "fixed deposit rate matrix",
        "fixed deposit interest rate matrix",
    ),
    ("FB-SOP-PAY-2026-V4", "22"): ("dispute arbitration", "chargeback workflow", "arbitration workflow"),
    ("FB-POL-CC-2026-V5", "22"): ("reward points", "reward redemption", "redemption matrix", "redeem points", "points accrual"),
    ("FB-POL-SAV-2026-V3", "22"): ("cutoff time", "cut-off time", "eft cutoff", "fund transfer cutoff", "neft cutoff", "rtgs cutoff"),
    ("FB-POL-KYC-SEC-2026-V5", "21"): (
        "zero liability fraud policy",
        "reporting timelines",
        "fraud liability",
    ),
    ("FB-POL-KYC-SEC-2026-V5", "22"): (
        "video kyc operating standards",
        "technical prerequisites",
        "enhanced due diligence",
    ),
}


class PolicyEvidenceValidator:
    """Hydrates fused retrieval candidates from SQLite and enforces financial/conflict safety."""

    def __init__(self, policy_db: PolicyDatabaseRepository) -> None:
        self.policy_db = policy_db

    @staticmethod
    def _build_financial_records(clause: PolicyClauseORM) -> list[FinancialValueRecord]:
        return [
            FinancialValueRecord(
                financial_value_id=fv.financial_value_id,
                clause_id=fv.clause_id,
                value_type=fv.value_type,
                original_value=fv.original_value,
                normalized_value=fv.normalized_value,
                currency=fv.currency,
                amount=fv.amount,
                lower_bound=fv.lower_bound,
                upper_bound=fv.upper_bound,
                min_inclusive=fv.min_inclusive,
                max_inclusive=fv.max_inclusive,
                unit=fv.unit,
                period=fv.period,
                conditions=fv.conditions,
                applicability=fv.applicability,
                is_uncertain=fv.is_uncertain,
                normalization_reason=fv.normalization_reason,
                source_page=fv.source_page,
            )
            for fv in clause.financial_values
        ]

    @staticmethod
    def _extract_uncertainty_reasons(clause: PolicyClauseORM) -> list[str]:
        reasons: list[str] = []
        if clause.uncertainty_reason:
            reasons.append(clause.uncertainty_reason)
        for fv in clause.financial_values:
            if fv.is_uncertain:
                msg = (
                    f"Quarantined financial value '{fv.original_value}' (amount=None): "
                    f"{fv.normalization_reason or 'ambiguous/corrupted numeral'}."
                )
                if msg not in reasons:
                    reasons.append(msg)
        return reasons

    def detect_missing_section_warnings(
        self,
        query: str,
        *,
        document_filter: str | None = None,
    ) -> list[MissingSectionWarning]:
        """Identify missing TOC sections relevant to the user query without fabricating answers."""
        missing_rows = self.policy_db.get_missing_sections()
        docs = {d.document_id: d for d in self.policy_db.list_documents()}
        query_lower = query.lower()
        query_tokens = set(re.findall(r"[a-z0-9]+", query_lower))
        warnings: list[MissingSectionWarning] = []

        for row in missing_rows:
            doc_id = row["document_id"]
            doc = docs.get(doc_id)
            doc_code = doc.document_code if doc else doc_id
            if document_filter and document_filter not in {doc_id, doc_code}:
                continue

            sec_num = row["section_number"]
            sec_title = row["section_title"]
            hints = MISSING_SECTION_HINTS.get((doc_code, sec_num), ())

            matched = any(h in query_lower for h in hints)
            if not matched:
                # Match explicit section-number queries scoped to this document (e.g., "KYC Section 22").
                doc_title_tokens = {
                    t
                    for t in re.findall(r"[a-z0-9]+", doc.document_title.lower() if doc else "")
                    if len(t) >= 3 and t not in {"finbase", "master", "manual", "policy", "guidelines", "document", "sop"}
                }
                if f"section {sec_num}" in query_lower and (doc_title_tokens & query_tokens):
                    matched = True

            if not matched:
                # Fallback token overlap: exclude product nouns and generic structure terms so routine
                # queries (e.g., Form 15G on fixed deposits, Video KYC hours) do not falsely trigger
                # unrelated missing-section warnings.
                title_tokens = {
                    t for t in re.findall(r"[a-z0-9]+", sec_title.lower())
                    if len(t) >= 4
                    and t
                    not in {
                        "matrix",
                        "workflow",
                        "policy",
                        "standards",
                        "master",
                        "section",
                        "interest",
                        "rate",
                        "rates",
                        "limit",
                        "limits",
                        "account",
                        "times",
                        "fixed",
                        "deposit",
                        "deposits",
                        "credit",
                        "card",
                        "cards",
                        "savings",
                        "personal",
                        "loan",
                        "loans",
                        "operating",
                        "technical",
                        "prerequisites",
                        "electronic",
                        "fund",
                        "transfer",
                        "video",
                    }
                }
                if len(title_tokens & query_tokens) >= 2:
                    matched = True

            if matched:
                warnings.append(
                    MissingSectionWarning(
                        document_id=doc_id,
                        document_code=doc_code,
                        section_number=sec_num,
                        section_title=sec_title,
                        reason=(
                            f"TOC lists Section {sec_num} ('{sec_title}') in {doc_code}, "
                            "but this section is missing from the supplied PDF text."
                        ),
                    )
                )
        return warnings

    @staticmethod
    def _matches_quarantined_topic(query_lower: str, clause: PolicyClauseORM) -> bool:
        """Check deterministically if a query targets the specific service/topic of a quarantined value."""
        text_lower = clause.normalized_text.lower()
        ref_lower = (clause.source_clause_ref or "").lower()

        # Specific code or exact corrupted token match
        if ref_lower and ref_lower in query_lower:
            return True
        for fv in clause.financial_values:
            if fv.is_uncertain and fv.original_value.lower() in query_lower:
                return True

        # Topic-based match for savings contactless tap row (I5,00,0)
        if "contactless tap" in text_lower:
            if "contactless" not in query_lower:
                return False
            # Exclude queries strictly scoped to credit cards when no savings/debit/comparison context exists
            savings_cues = ("saving", "debit", "bank account", "compare", "all ", "sav-ops")
            if "credit card" in query_lower and not any(cue in query_lower for cue in savings_cues):
                return False
            return True

        # Topic-based match for personal loan cancellation / reversal fee row (I1,00,0)
        if "loan cancellation / reversal fee" in text_lower:
            cancellation_cues = (
                "loan cancellation",
                "cancellation fee",
                "reversal fee",
                "cancel my loan",
                "cancel loan",
                "cancel personal loan",
            )
            return any(cue in query_lower for cue in cancellation_cues)

        return False

    def find_relevant_quarantined_clauses(
        self,
        query: str,
        *,
        present_ids: set[str],
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> list[PolicyClauseORM]:
        """Identify canonical quarantined clauses relevant to the query topic when missed by top-k."""
        query_lower = query.lower()
        matched: list[PolicyClauseORM] = []
        for q_cl in self.policy_db.get_canonical_quarantined_clauses():
            if q_cl.clause_id in present_ids:
                continue
            if document_filter and document_filter not in {
                q_cl.document_id,
                q_cl.document.document_code,
            }:
                continue
            if section_filter and q_cl.section_number != section_filter:
                continue
            if clause_type_filter and q_cl.clause_type != clause_type_filter:
                continue
            if effective_date_filter and q_cl.effective_date != effective_date_filter:
                continue
            if self._matches_quarantined_topic(query_lower, q_cl):
                matched.append(q_cl)
        return matched

    def _load_triggered_conflicts(
        self,
        candidate_ids: list[str],
        clauses_map: dict[str, PolicyClauseORM],
    ) -> dict[str, PolicyConflictRecord]:
        """Collect and fetch all PolicyConflictRecord entries referenced by candidates."""
        referenced_conflict_ids: list[str] = []
        for cid in candidate_ids:
            clause = clauses_map.get(cid)
            if clause is None:
                continue
            for conf_id in json.loads(clause.conflict_ids_json or "[]"):
                if conf_id not in referenced_conflict_ids:
                    referenced_conflict_ids.append(conf_id)

        return self.policy_db.get_conflicts_by_ids(referenced_conflict_ids)

    def _expand_conflicting_siblings(
        self,
        candidate_ids: list[str],
        clauses_map: dict[str, PolicyClauseORM],
        conflicts_map: dict[str, PolicyConflictRecord],
        present_ids: set[str],
    ) -> list[tuple[FusedCandidate, PolicyClauseORM]]:
        """Append canonical contradictory clauses from other sections so both sides are visible."""
        if not conflicts_map:
            return []

        all_sibling_ids: list[str] = []
        seen_lookup: set[str] = set()
        for conf in conflicts_map.values():
            for sib_id in conf.conflicting_clause_ids:
                if sib_id not in present_ids and sib_id not in seen_lookup:
                    all_sibling_ids.append(sib_id)
                    seen_lookup.add(sib_id)

        sib_map = self.policy_db.get_clauses_by_ids(all_sibling_ids)

        # Track section+type pairs already represented per conflict to avoid redundant clones.
        seen_sections: dict[str, set[str]] = {}
        for cid in candidate_ids:
            clause = clauses_map.get(cid)
            if clause is None:
                continue
            for conf_id in json.loads(clause.conflict_ids_json or "[]"):
                seen_sections.setdefault(conf_id, set()).add(
                    f"{clause.section_number}:{clause.clause_type}"
                )

        expanded: list[tuple[FusedCandidate, PolicyClauseORM]] = []
        for conf in conflicts_map.values():
            if len(expanded) >= 6:
                break
            expanded.extend(
                self._pick_siblings_for_conflict(
                    conf=conf,
                    sib_map=sib_map,
                    seen_secs=seen_sections.setdefault(conf.conflict_id, set()),
                    present_ids=present_ids,
                    clauses_map=clauses_map,
                    remaining_slots=6 - len(expanded),
                )
            )
        return expanded

    @staticmethod
    def _pick_siblings_for_conflict(
        *,
        conf: PolicyConflictRecord,
        sib_map: dict[str, PolicyClauseORM],
        seen_secs: set[str],
        present_ids: set[str],
        clauses_map: dict[str, PolicyClauseORM],
        remaining_slots: int,
    ) -> list[tuple[FusedCandidate, PolicyClauseORM]]:
        """Select up to two canonical siblings from distinct section/type pairs for one conflict."""
        picked: list[tuple[FusedCandidate, PolicyClauseORM]] = []
        max_for_conflict = min(2, remaining_slots)

        for sib_id in conf.conflicting_clause_ids:
            if len(picked) >= max_for_conflict:
                break
            if sib_id in present_ids:
                continue

            sib_clause = sib_map.get(sib_id)
            if sib_clause is None or sib_clause.duplicate_status not in {"unique", "canonical"}:
                continue

            sec_key = f"{sib_clause.section_number}:{sib_clause.clause_type}"
            if sec_key in seen_secs:
                continue

            seen_secs.add(sec_key)
            present_ids.add(sib_id)
            clauses_map[sib_id] = sib_clause
            candidate = FusedCandidate(
                clause_id=sib_id,
                rrf_score=0.0,
                retrieval_methods=["conflict_expansion"],
            )
            picked.append((candidate, sib_clause))

        return picked

    def validate_and_enrich(
        self,
        query: str,
        candidates: list[FusedCandidate],
        *,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
        expand_conflicts: bool = True,
    ) -> tuple[list[RetrievedEvidenceItem], list[MissingSectionWarning]]:
        """Hydrate fused candidates from SQLite, expand conflicts & quarantined values, check missing sections."""
        candidate_ids = [c.clause_id for c in candidates]
        clauses_map = self.policy_db.get_clauses_by_ids(candidate_ids)
        conflicts_map = self._load_triggered_conflicts(candidate_ids, clauses_map)

        present_ids = set(candidate_ids)
        sibling_candidates: list[tuple[FusedCandidate, PolicyClauseORM]] = []
        if expand_conflicts and conflicts_map:
            sibling_candidates = self._expand_conflicting_siblings(
                candidate_ids, clauses_map, conflicts_map, present_ids
            )

        # Deterministic check for topic-relevant quarantined financial values even if missed by top-k.
        quarantined_matches = self.find_relevant_quarantined_clauses(
            query,
            present_ids=present_ids,
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )
        quarantined_candidates: list[tuple[FusedCandidate, PolicyClauseORM]] = []
        for q_clause in quarantined_matches:
            present_ids.add(q_clause.clause_id)
            clauses_map[q_clause.clause_id] = q_clause
            quarantined_candidates.append(
                (
                    FusedCandidate(
                        clause_id=q_clause.clause_id,
                        rrf_score=0.0,
                        retrieval_methods=["quarantined_lookup"],
                    ),
                    q_clause,
                )
            )

        items: list[RetrievedEvidenceItem] = []
        for cand in candidates:
            clause = clauses_map.get(cand.clause_id)
            if clause is not None:
                items.append(self._to_evidence_item(cand, clause, conflicts_map))

        for extra_cand, extra_clause in sibling_candidates + quarantined_candidates:
            items.append(self._to_evidence_item(extra_cand, extra_clause, conflicts_map))

        missing_warnings = self.detect_missing_section_warnings(
            query, document_filter=document_filter
        )
        return items, missing_warnings

    def _to_evidence_item(
        self,
        cand: FusedCandidate,
        cl: PolicyClauseORM,
        conflicts_map: dict[str, PolicyConflictRecord],
    ) -> RetrievedEvidenceItem:
        conf_ids: list[str] = json.loads(cl.conflict_ids_json or "[]")
        conf_objs = [conflicts_map[cid] for cid in conf_ids if cid in conflicts_map]
        uncertainty_reasons = self._extract_uncertainty_reasons(cl)
        return RetrievedEvidenceItem(
            clause_id=cl.clause_id,
            document_id=cl.document_id,
            document_code=cl.document.document_code,
            document_title=cl.document.document_title,
            source_filename=cl.document.source_filename,
            section_number=cl.section_number,
            section_title=cl.section_title,
            clause_type=cl.clause_type,
            page_number=cl.page_number,
            effective_date=cl.effective_date,
            original_text=cl.original_text,
            normalized_text=cl.normalized_text,
            dense_score=cand.dense_score,
            dense_rank=cand.dense_rank,
            bm25_score=cand.bm25_score,
            bm25_rank=cand.bm25_rank,
            rrf_score=cand.rrf_score,
            rerank_score=cand.rerank_score,
            retrieval_methods=cand.retrieval_methods,  # type: ignore[arg-type]
            quality_status=cl.quality_status,
            is_uncertain=cl.is_uncertain,
            uncertainty_reasons=uncertainty_reasons,
            has_unresolved_conflict=bool(conf_objs),
            conflict_ids=conf_ids,
            conflicts=conf_objs,
            financial_values=self._build_financial_records(cl),
        )
