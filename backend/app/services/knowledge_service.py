"""Knowledge base orchestration service: SQLite seeding, Qdrant indexing, BM25, and lookups."""

from pathlib import Path
import threading

from ..core.exceptions import FinBaseError
from ..core.logging import get_logger
from ..rag.bm25 import BM25PolicyRetriever
from ..rag.embeddings import BaseEmbeddingService
from ..repositories.policy_db import PolicyDatabaseRepository
from ..repositories.qdrant_store import QdrantPolicyRepository
from ..schemas.knowledge import (
    ClauseDetailResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    IndexKnowledgeResponse,
    KnowledgeHealthResponse,
)

logger = get_logger(__name__)


class IndexingInProgressError(FinBaseError):
    """Raised when an indexing request arrives while another indexing run is active."""

    status_code = 409
    error_code = "INDEXING_IN_PROGRESS"


class KnowledgeService:
    """Coordinates structured SQLite seeding, vector indexing, BM25 indexing, and inspection."""

    def __init__(
        self,
        *,
        policy_db: PolicyDatabaseRepository,
        qdrant_store: QdrantPolicyRepository,
        bm25_retriever: BM25PolicyRetriever,
        embedding_service: BaseEmbeddingService,
        processed_dir: Path,
        structured_dir: Path,
        embedding_batch_size: int = 32,
    ) -> None:
        self.policy_db = policy_db
        self.qdrant_store = qdrant_store
        self.bm25_retriever = bm25_retriever
        self.embedding_service = embedding_service
        self.processed_dir = processed_dir
        self.structured_dir = structured_dir
        self.embedding_batch_size = embedding_batch_size
        self._index_lock = threading.Lock()
        self._is_indexing = False

    def run_indexing(self, *, rebuild: bool = False) -> IndexKnowledgeResponse:
        """Seed SQLite, embed canonical clauses, upsert to Qdrant, and build BM25 index."""
        if not self._index_lock.acquire(blocking=False):
            raise IndexingInProgressError(
                "Knowledge base indexing is already in progress. Please retry shortly."
            )

        self._is_indexing = True
        try:
            seed_stats = self.policy_db.seed_from_phase2_artifacts(
                processed_dir=self.processed_dir,
                structured_dir=self.structured_dir,
            )
            canonical_clauses = self.policy_db.get_canonical_clauses()

            qdrant_stats = self.qdrant_store.upsert_canonical_clauses(
                canonical_clauses,
                rebuild=rebuild,
                batch_size=self.embedding_batch_size,
            )
            bm25_stats = self.bm25_retriever.build_index(canonical_clauses, save=True)

            canonical_count = len(canonical_clauses)
            consistency_verified = (
                qdrant_stats["qdrant_points_count"] == canonical_count
                and bm25_stats["bm25_documents_count"] == canonical_count
            )

            logger.info(
                "Completed knowledge base indexing",
                extra={
                    "rebuild": rebuild,
                    "canonical_clauses": canonical_count,
                    "qdrant_points": qdrant_stats["qdrant_points_count"],
                    "bm25_docs": bm25_stats["bm25_documents_count"],
                    "consistency_verified": consistency_verified,
                },
            )

            return IndexKnowledgeResponse(
                status="completed",
                rebuild=rebuild,
                documents_seeded=seed_stats["documents_seeded"],
                total_clauses_seeded=seed_stats["total_clauses_seeded"],
                canonical_clauses_indexed=canonical_count,
                financial_values_seeded=seed_stats["financial_values_seeded"],
                conflicts_seeded=seed_stats["conflicts_seeded"],
                quality_issues_seeded=seed_stats["quality_issues_seeded"],
                embeddings_generated=qdrant_stats["embeddings_generated"],
                embeddings_reused=qdrant_stats["embeddings_reused"],
                qdrant_points_count=qdrant_stats["qdrant_points_count"],
                bm25_documents_count=bm25_stats["bm25_documents_count"],
                embedding_model=self.embedding_service.model_name,
                embedding_dimension=self.embedding_service.expected_dimension,
                consistency_verified=consistency_verified,
            )
        finally:
            self._is_indexing = False
            self._index_lock.release()

    def get_health(self) -> KnowledgeHealthResponse:
        """Report health and readiness across SQLite, Qdrant, OpenAI embeddings, and BM25."""
        sqlite_health = self.policy_db.get_health_stats()
        qdrant_health = self.qdrant_store.health_check()
        bm25_health = self.bm25_retriever.health_check()

        return KnowledgeHealthResponse(
            sqlite_status=sqlite_health["status"],
            sqlite_details=sqlite_health["details"],
            qdrant_status=qdrant_health["status"],
            qdrant_mode=self.qdrant_store.mode,
            collection_name=self.qdrant_store.collection_name,
            embedding_model=self.embedding_service.model_name,
            embedding_model_loaded=self.embedding_service.is_loaded,
            embedding_dimensions=self.embedding_service.expected_dimension,
            bm25_status=bm25_health["status"],
            bm25_documents_count=int(bm25_health.get("documents_count", 0)),
            indexed_clause_count=int(qdrant_health.get("points_count", 0)),
            indexing_status="running" if self._is_indexing else "idle",
        )

    def list_documents(self) -> DocumentListResponse:
        """Return all indexed FinBase documents."""
        docs = self.policy_db.list_documents()
        return DocumentListResponse(count=len(docs), documents=docs)

    def get_document_detail(self, document_id: str) -> DocumentDetailResponse:
        """Return document metadata, clause breakdown, and conflicts."""
        return self.policy_db.get_document_detail(document_id)

    def get_clause_detail(self, clause_id: str) -> ClauseDetailResponse:
        """Return full structured details for a single clause."""
        return self.policy_db.get_clause_detail(clause_id)
