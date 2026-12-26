"""SQLite structured policy repository with transactional, idempotent Phase 2.1 seeding."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, func, or_, select
from sqlalchemy.orm import Session, selectinload

from ..core.exceptions import ConfigurationError, NotFoundError
from ..core.logging import get_logger
from ..models.database import (
    Base,
    DataQualityIssueORM,
    DocumentORM,
    FinancialValueORM,
    PolicyClauseORM,
    PolicyConflictORM,
)
from ..schemas.knowledge import (
    ClauseDetailResponse,
    DocumentDetailResponse,
    DocumentSummary,
    FinancialValueRecord,
    PolicyConflictRecord,
)

logger = get_logger(__name__)

# Bridges Phase 2.1 issue_id prefixes on PolicyClause.conflict_ids to structured PolicyConflict.conflict_id
ISSUE_TO_CONFLICT_ID_MAP: dict[str, str] = {
    "ISS-CONFLICT-PAY-SLA": "CONF-PAY-SLA-001",
    "ISS-CONFLICT-CC-WAIVER-PERIOD": "CONF-CC-WAIVER-001",
    "ISS-CONFLICT-SAV-ATM-GST": "CONF-SAV-ATM-GST-001",
    "ISS-CONFLICT-PL-MANDATE-FEE": "CONF-PL-MANDATE-001",
    "ISS-CONFLICT-PL-FORECLOSURE-GST": "CONF-PL-FORECLOSURE-001",
    "ISS-CONFLICT-KYC-2FA-SCOPE": "CONF-KYC-2FA-001",
}


def _infer_value_type(fv: dict[str, Any]) -> str:
    if fv.get("lower_bound") is not None or fv.get("upper_bound") is not None:
        return "currency_range"
    unit = str(fv.get("unit") or "")
    if "percent" in unit:
        return "percentage"
    if "tat_" in unit:
        return "sla"
    return "currency"


def _infer_period(unit: str | None) -> str | None:
    if not unit:
        return None
    if "per_annum" in unit or "per_year" in unit:
        return "annual"
    if "per_month" in unit:
        return "monthly"
    if "per_day" in unit:
        return "daily"
    if "business_days" in unit:
        return "business_days"
    if "calendar_days" in unit:
        return "calendar_days"
    return None


class PolicyDatabaseRepository:
    """Repository managing SQLite storage for FinBase structured policies and audit records."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            echo=False,
            future=True,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    def initialize_schema(self) -> None:
        """Create all tables and indexes if they do not exist."""
        Base.metadata.create_all(self.engine)

    def seed_from_phase2_artifacts(
        self,
        *,
        processed_dir: Path,
        structured_dir: Path,
    ) -> dict[str, int]:
        """Idempotently seed SQLite from Phase 2.1 JSON artifacts inside a single transaction."""
        docs_path = processed_dir / "extracted_documents.json"
        policy_path = structured_dir / "policy_records.json"
        issues_path = structured_dir / "data_quality_issues.json"

        for required in (docs_path, policy_path, issues_path):
            if not required.exists():
                raise ConfigurationError(
                    f"Required Phase 2.1 artifact not found: {required}"
                )

        try:
            docs_payload = json.loads(docs_path.read_text(encoding="utf-8"))
            policy_payload = json.loads(policy_path.read_text(encoding="utf-8"))
            issues_payload = json.loads(issues_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Corrupted Phase 2.1 JSON artifact: {exc}") from exc

        self.initialize_schema()

        documents = docs_payload.get("documents", [])
        clauses = policy_payload.get("policy_clauses", [])
        conflicts = policy_payload.get("policy_conflicts", [])
        issues = issues_payload.get("issues", [])

        # Precompute clause <-> conflict links (mapping both ISS-CONFLICT-* and CONF-* IDs)
        conflict_to_clause_ids: dict[str, list[str]] = {
            c["conflict_id"]: [] for c in conflicts
        }
        canonical_or_unique_count = 0
        fin_val_count = 0

        with Session(self.engine) as session:
            with session.begin():
                self._seed_documents(session, documents)
                canonical_or_unique_count, fin_val_count = self._seed_clauses_and_values(
                    session, clauses, conflict_to_clause_ids
                )
                self._seed_conflicts(session, conflicts, conflict_to_clause_ids)
                self._seed_quality_issues(session, issues)

        logger.info(
            "Seeded SQLite structured policy database",
            extra={
                "db_path": str(self.db_path),
                "documents": len(documents),
                "clauses": len(clauses),
                "canonical_clauses": canonical_or_unique_count,
                "financial_values": fin_val_count,
                "conflicts": len(conflicts),
                "issues": len(issues),
            },
        )
        return {
            "documents_seeded": len(documents),
            "total_clauses_seeded": len(clauses),
            "canonical_clauses": canonical_or_unique_count,
            "financial_values_seeded": fin_val_count,
            "conflicts_seeded": len(conflicts),
            "quality_issues_seeded": len(issues),
        }

    @staticmethod
    def _seed_documents(session: Session, documents: list[dict[str, Any]]) -> None:
        """Merge source document records idempotently into SQLite."""
        for doc in documents:
            session.merge(
                DocumentORM(
                    document_id=doc["source_document_id"],
                    document_code=doc.get("document_code") or doc["source_document_id"],
                    document_title=doc.get("document_title") or "",
                    expected_domain=doc.get("expected_domain"),
                    effective_date=doc.get("effective_date"),
                    issuing_authority=doc.get("issuing_authority"),
                    classification=doc.get("classification"),
                    source_filename=doc["original_filename"],
                    total_pages=int(doc.get("page_count", 0)),
                    document_hash=doc["file_sha256"],
                    extraction_status=doc["extraction_status"],
                    ingestion_version=doc.get("pipeline_version", "0.2.0"),
                    toc_entries_json=json.dumps(doc.get("toc_entries", []), ensure_ascii=False),
                )
            )

    @staticmethod
    def _seed_clauses_and_values(
        session: Session,
        clauses: list[dict[str, Any]],
        conflict_to_clause_ids: dict[str, list[str]],
    ) -> tuple[int, int]:
        """Merge policy clauses and extracted financial values idempotently into SQLite."""
        canonical_or_unique_count = 0
        fin_val_count = 0

        for cl in clauses:
            clause_id = cl["clause_record_id"]
            mapped_conf_ids: list[str] = []
            for raw_cid in cl.get("conflict_ids", []):
                mapped = ISSUE_TO_CONFLICT_ID_MAP.get(raw_cid, raw_cid)
                if mapped not in mapped_conf_ids:
                    mapped_conf_ids.append(mapped)
                if mapped in conflict_to_clause_ids and clause_id not in conflict_to_clause_ids[mapped]:
                    conflict_to_clause_ids[mapped].append(clause_id)

            fin_values = cl.get("financial_values", [])
            uncertain_reasons = [
                fv.get("normalization_reason")
                for fv in fin_values
                if fv.get("is_uncertain") and fv.get("normalization_reason")
            ]
            is_uncertain = (
                cl.get("quality_status") in {"corrupted", "uncertain"}
                or any(fv.get("is_uncertain", False) for fv in fin_values)
            )
            if cl.get("quality_status") == "uncertain" and not uncertain_reasons:
                uncertain_reasons.append(
                    "Clause derived from uncertain table structure (e.g. headerless continuation or fragment)."
                )

            if cl.get("duplicate_status") in {"unique", "canonical"}:
                canonical_or_unique_count += 1

            session.merge(
                PolicyClauseORM(
                    clause_id=clause_id,
                    document_id=cl["source_document_id"],
                    source_clause_ref=cl.get("clause_id"),
                    section_number=cl["section_number"],
                    section_title=cl["section_title"],
                    clause_type=cl["clause_type"],
                    topic=cl.get("topic", ""),
                    original_text=cl["raw_text"],
                    normalized_text=cl["normalized_text"],
                    page_number=int(cl["page_start"]),
                    page_end=int(cl["page_end"]),
                    effective_date=cl.get("effective_date"),
                    quality_status=cl.get("quality_status", "verified"),
                    is_uncertain=is_uncertain,
                    uncertainty_reason="; ".join(uncertain_reasons) if uncertain_reasons else None,
                    duplicate_status=cl.get("duplicate_status", "unique"),
                    canonical_id=cl.get("canonical_id"),
                    duplicate_group_id=cl.get("duplicate_group_id"),
                    conflict_ids_json=json.dumps(mapped_conf_ids, ensure_ascii=False),
                    extraction_method=cl.get("extraction_method", "pymupdf"),
                    raw_sha256=cl["raw_sha256"],
                    normalized_sha256=cl["normalized_sha256"],
                )
            )

            for idx, fv in enumerate(fin_values, start=1):
                fin_val_count += 1
                fv_id = f"{clause_id}-FV-{idx:03d}"
                session.merge(
                    FinancialValueORM(
                        financial_value_id=fv_id,
                        clause_id=clause_id,
                        document_id=fv.get("source_document_id") or cl["source_document_id"],
                        value_type=_infer_value_type(fv),
                        original_value=fv["original_text"],
                        normalized_value=fv.get("normalized_text"),
                        currency=fv.get("currency"),
                        amount=fv.get("amount"),
                        lower_bound=fv.get("lower_bound"),
                        upper_bound=fv.get("upper_bound"),
                        min_inclusive=fv.get("min_inclusive"),
                        max_inclusive=fv.get("max_inclusive"),
                        unit=fv.get("unit"),
                        period=_infer_period(fv.get("unit")),
                        conditions=fv.get("condition"),
                        applicability=fv.get("applicability"),
                        is_uncertain=bool(fv.get("is_uncertain", False)),
                        normalization_reason=fv.get("normalization_reason"),
                        source_page=int(fv.get("page_number") or cl["page_start"]),
                    )
                )

        return canonical_or_unique_count, fin_val_count

    @staticmethod
    def _seed_conflicts(
        session: Session,
        conflicts: list[dict[str, Any]],
        conflict_to_clause_ids: dict[str, list[str]],
    ) -> None:
        """Merge unresolved policy conflict records into SQLite."""
        for conf in conflicts:
            cid = conf["conflict_id"]
            session.merge(
                PolicyConflictORM(
                    conflict_id=cid,
                    document_id=conf["source_document_id"],
                    conflicting_clause_ids_json=json.dumps(
                        conflict_to_clause_ids.get(cid, []), ensure_ascii=False
                    ),
                    conflicting_values_json=json.dumps(
                        conf.get("conflicting_values", []), ensure_ascii=False
                    ),
                    source_sections_json=json.dumps(
                        conf.get("source_sections", []), ensure_ascii=False
                    ),
                    source_pages_json=json.dumps(
                        conf.get("source_pages", []), ensure_ascii=False
                    ),
                    original_text_json=json.dumps(
                        conf.get("original_text", []), ensure_ascii=False
                    ),
                    conflict_description=conf["conflict_description"],
                    severity=conf["severity"],
                    resolution_status=conf.get("resolution_status", "unresolved"),
                )
            )

    @staticmethod
    def _seed_quality_issues(session: Session, issues: list[dict[str, Any]]) -> None:
        """Merge Phase 2.1 data-quality and missing-section records into SQLite."""
        for iss in issues:
            session.merge(
                DataQualityIssueORM(
                    issue_id=iss["issue_id"],
                    document_id=iss.get("source_document_id"),
                    clause_id=iss.get("clause_id"),
                    issue_type=iss["issue_type"],
                    severity=iss["severity"],
                    source_pages_json=json.dumps(iss.get("page_numbers", []), ensure_ascii=False),
                    section_number=iss.get("section_number"),
                    section_title=iss.get("section_title"),
                    title=iss["title"],
                    description=iss["description"],
                    raw_evidence_json=json.dumps(iss.get("raw_evidence", []), ensure_ascii=False),
                    is_resolved=bool(iss.get("is_resolved", False)),
                    resolution_policy=iss["resolution_policy"],
                )
            )

    def get_canonical_clauses(
        self,
        *,
        document_id: str | None = None,
        section_number: str | None = None,
        clause_type: str | None = None,
        effective_date: str | None = None,
    ) -> list[PolicyClauseORM]:
        """Return canonical/unique clauses ordered deterministically, with optional filters."""
        with Session(self.engine) as session:
            stmt = (
                select(PolicyClauseORM)
                .options(
                    selectinload(PolicyClauseORM.document),
                    selectinload(PolicyClauseORM.financial_values),
                )
                .where(PolicyClauseORM.duplicate_status.in_(["unique", "canonical"]))
                .order_by(PolicyClauseORM.clause_id)
            )
            if document_id:
                stmt = stmt.join(PolicyClauseORM.document).where(
                    or_(
                        PolicyClauseORM.document_id == document_id,
                        DocumentORM.document_code == document_id,
                    )
                )
            if section_number:
                stmt = stmt.where(PolicyClauseORM.section_number == section_number)
            if clause_type:
                stmt = stmt.where(PolicyClauseORM.clause_type == clause_type)
            if effective_date:
                stmt = stmt.where(PolicyClauseORM.effective_date == effective_date)
            return list(session.scalars(stmt).all())

    def get_clauses_by_ids(self, clause_ids: list[str]) -> dict[str, PolicyClauseORM]:
        """Batch fetch clauses with document and financial_values relationships."""
        if not clause_ids:
            return {}
        with Session(self.engine) as session:
            stmt = (
                select(PolicyClauseORM)
                .options(
                    selectinload(PolicyClauseORM.document),
                    selectinload(PolicyClauseORM.financial_values),
                )
                .where(PolicyClauseORM.clause_id.in_(clause_ids))
            )
            rows = session.scalars(stmt).all()
            return {row.clause_id: row for row in rows}

    def get_all_conflicts(self) -> list[PolicyConflictRecord]:
        """Return all policy conflict records."""
        with Session(self.engine) as session:
            rows = session.scalars(
                select(PolicyConflictORM).order_by(PolicyConflictORM.conflict_id)
            ).all()
            return [self._conflict_orm_to_schema(r) for r in rows]

    def get_conflicts_by_ids(self, conflict_ids: list[str]) -> dict[str, PolicyConflictRecord]:
        """Fetch structured PolicyConflictRecord objects by ID."""
        if not conflict_ids:
            return {}
        with Session(self.engine) as session:
            rows = session.scalars(
                select(PolicyConflictORM).where(
                    PolicyConflictORM.conflict_id.in_(conflict_ids)
                )
            ).all()
            return {r.conflict_id: self._conflict_orm_to_schema(r) for r in rows}

    def get_missing_sections(self, document_id: str | None = None) -> list[dict[str, str]]:
        """Return missing TOC section metadata from data_quality_issues."""
        with Session(self.engine) as session:
            stmt = select(DataQualityIssueORM).where(
                DataQualityIssueORM.issue_type == "missing_toc_section"
            )
            if document_id:
                stmt = stmt.where(DataQualityIssueORM.document_id == document_id)
            stmt = stmt.order_by(DataQualityIssueORM.document_id, DataQualityIssueORM.section_number)
            rows = session.scalars(stmt).all()
            return [
                {
                    "issue_id": r.issue_id,
                    "document_id": r.document_id or "",
                    "section_number": r.section_number or "",
                    "section_title": r.section_title or "",
                    "description": r.description,
                }
                for r in rows
            ]

    def get_canonical_quarantined_clauses(self) -> list[PolicyClauseORM]:
        """Return canonical/unique clauses containing quarantined (amount=None) financial values."""
        with Session(self.engine) as session:
            stmt = (
                select(PolicyClauseORM)
                .join(PolicyClauseORM.financial_values)
                .options(
                    selectinload(PolicyClauseORM.document),
                    selectinload(PolicyClauseORM.financial_values),
                )
                .where(
                    PolicyClauseORM.duplicate_status.in_(["unique", "canonical"]),
                    FinancialValueORM.is_uncertain.is_(True),
                )
                .distinct()
                .order_by(PolicyClauseORM.clause_id)
            )
            return list(session.scalars(stmt).all())

    def list_documents(self) -> list[DocumentSummary]:
        """Return all indexed documents with clause, conflict, and missing-section counts."""
        with Session(self.engine) as session:
            docs = session.scalars(
                select(DocumentORM).order_by(DocumentORM.source_filename)
            ).all()
            missing_rows = session.scalars(
                select(DataQualityIssueORM).where(
                    DataQualityIssueORM.issue_type == "missing_toc_section"
                )
            ).all()
            missing_by_doc: dict[str, list[dict[str, str]]] = {}
            for m in missing_rows:
                if m.document_id:
                    missing_by_doc.setdefault(m.document_id, []).append(
                        {
                            "section_number": m.section_number or "",
                            "section_title": m.section_title or "",
                        }
                    )

            summaries: list[DocumentSummary] = []
            for d in docs:
                total_cl = session.scalar(
                    select(func.count(PolicyClauseORM.clause_id)).where(
                        PolicyClauseORM.document_id == d.document_id
                    )
                ) or 0
                canon_cl = session.scalar(
                    select(func.count(PolicyClauseORM.clause_id)).where(
                        PolicyClauseORM.document_id == d.document_id,
                        PolicyClauseORM.duplicate_status.in_(["unique", "canonical"]),
                    )
                ) or 0
                conf_cnt = session.scalar(
                    select(func.count(PolicyConflictORM.conflict_id)).where(
                        PolicyConflictORM.document_id == d.document_id
                    )
                ) or 0
                summaries.append(
                    DocumentSummary(
                        document_id=d.document_id,
                        document_code=d.document_code,
                        document_title=d.document_title,
                        expected_domain=d.expected_domain,
                        effective_date=d.effective_date,
                        issuing_authority=d.issuing_authority,
                        source_filename=d.source_filename,
                        total_pages=d.total_pages,
                        document_hash=d.document_hash,
                        ingestion_version=d.ingestion_version,
                        total_clauses=int(total_cl),
                        canonical_clauses=int(canon_cl),
                        conflict_count=int(conf_cnt),
                        missing_sections=missing_by_doc.get(d.document_id, []),
                    )
                )
            return summaries

    def get_document_detail(self, document_id: str) -> DocumentDetailResponse:
        """Return detailed metadata, clause breakdown, and conflicts for one document."""
        summaries = {s.document_id: s for s in self.list_documents()}
        target = summaries.get(document_id)
        if target is None:
            for s in summaries.values():
                if s.document_code == document_id:
                    target = s
                    break
        if target is None:
            raise NotFoundError(
                f"Document '{document_id}' not found.",
                details={"document_id": document_id},
            )

        with Session(self.engine) as session:
            clauses = session.scalars(
                select(PolicyClauseORM).where(
                    PolicyClauseORM.document_id == target.document_id
                )
            ).all()
            type_counts = Counter(c.clause_type for c in clauses)
            uncertain_count = sum(1 for c in clauses if c.is_uncertain)
            conflicts = session.scalars(
                select(PolicyConflictORM).where(
                    PolicyConflictORM.document_id == target.document_id
                )
            ).all()

        return DocumentDetailResponse(
            document=target,
            clause_counts_by_type=dict(sorted(type_counts.items())),
            uncertain_clause_count=uncertain_count,
            conflicts=[self._conflict_orm_to_schema(c) for c in conflicts],
        )

    def get_clause_detail(self, clause_id: str) -> ClauseDetailResponse:
        """Return full structured details, financial values, conflicts, and issues for a clause."""
        with Session(self.engine) as session:
            cl = session.scalar(
                select(PolicyClauseORM)
                .options(
                    selectinload(PolicyClauseORM.document),
                    selectinload(PolicyClauseORM.financial_values),
                )
                .where(PolicyClauseORM.clause_id == clause_id)
            )
            if cl is None:
                raise NotFoundError(
                    f"Clause '{clause_id}' not found.",
                    details={"clause_id": clause_id},
                )

            conf_ids: list[str] = json.loads(cl.conflict_ids_json or "[]")
            conflicts: list[PolicyConflictRecord] = []
            if conf_ids:
                conf_rows = session.scalars(
                    select(PolicyConflictORM).where(
                        PolicyConflictORM.conflict_id.in_(conf_ids)
                    )
                ).all()
                conflicts = [self._conflict_orm_to_schema(r) for r in conf_rows]

            issue_rows = session.scalars(
                select(DataQualityIssueORM).where(
                    (DataQualityIssueORM.clause_id == cl.source_clause_ref)
                    | (
                        (DataQualityIssueORM.document_id == cl.document_id)
                        & (DataQualityIssueORM.issue_type == "corrupted_numeric_value")
                    )
                )
            ).all()
            related_issues = [
                {
                    "issue_id": i.issue_id,
                    "issue_type": i.issue_type,
                    "severity": i.severity,
                    "title": i.title,
                    "description": i.description,
                }
                for i in issue_rows
                if cl.is_uncertain or i.clause_id == cl.source_clause_ref
            ]

            fin_records = [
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
                for fv in cl.financial_values
            ]

            return ClauseDetailResponse(
                clause_id=cl.clause_id,
                document_id=cl.document_id,
                document_code=cl.document.document_code,
                document_title=cl.document.document_title,
                source_filename=cl.document.source_filename,
                source_clause_ref=cl.source_clause_ref,
                section_number=cl.section_number,
                section_title=cl.section_title,
                clause_type=cl.clause_type,
                topic=cl.topic,
                original_text=cl.original_text,
                normalized_text=cl.normalized_text,
                page_number=cl.page_number,
                page_end=cl.page_end,
                effective_date=cl.effective_date,
                quality_status=cl.quality_status,
                is_uncertain=cl.is_uncertain,
                uncertainty_reason=cl.uncertainty_reason,
                duplicate_status=cl.duplicate_status,
                canonical_id=cl.canonical_id,
                duplicate_group_id=cl.duplicate_group_id,
                financial_values=fin_records,
                conflicts=conflicts,
                related_issues=related_issues,
            )

    def get_health_stats(self) -> dict[str, Any]:
        """Inspect SQLite table readiness and record counts."""
        if not self.db_path.exists():
            return {"status": "not_initialized", "details": {"db_path": str(self.db_path)}}
        try:
            with Session(self.engine) as session:
                docs = session.scalar(select(func.count(DocumentORM.document_id))) or 0
                clauses = session.scalar(select(func.count(PolicyClauseORM.clause_id))) or 0
                canon = (
                    session.scalar(
                        select(func.count(PolicyClauseORM.clause_id)).where(
                            PolicyClauseORM.duplicate_status.in_(["unique", "canonical"])
                        )
                    )
                    or 0
                )
                fin_vals = session.scalar(select(func.count(FinancialValueORM.financial_value_id))) or 0
                conflicts = session.scalar(select(func.count(PolicyConflictORM.conflict_id))) or 0
                issues = session.scalar(select(func.count(DataQualityIssueORM.issue_id))) or 0
            return {
                "status": "ok" if docs > 0 else "not_initialized",
                "details": {
                    "db_path": str(self.db_path),
                    "documents": int(docs),
                    "total_clauses": int(clauses),
                    "canonical_clauses": int(canon),
                    "financial_values": int(fin_vals),
                    "policy_conflicts": int(conflicts),
                    "data_quality_issues": int(issues),
                },
            }
        except Exception as exc:
            return {"status": "error", "details": {"error": str(exc)}}

    @staticmethod
    def _conflict_orm_to_schema(row: PolicyConflictORM) -> PolicyConflictRecord:
        return PolicyConflictRecord(
            conflict_id=row.conflict_id,
            document_id=row.document_id,
            conflicting_clause_ids=json.loads(row.conflicting_clause_ids_json or "[]"),
            conflicting_values=json.loads(row.conflicting_values_json or "[]"),
            source_sections=json.loads(row.source_sections_json or "[]"),
            source_pages=json.loads(row.source_pages_json or "[]"),
            original_text=json.loads(row.original_text_json or "[]"),
            conflict_description=row.conflict_description,
            severity=row.severity,
            resolution_status=row.resolution_status,
        )
