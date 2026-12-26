"""Application service container and FastAPI dependency providers."""

from dataclasses import dataclass

from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel

from ..core.config import Settings
from ..core.exceptions import ConfigurationError
from ..rag.bm25 import BM25PolicyRetriever
from ..rag.embeddings import BaseEmbeddingService, BgeEmbeddingService
from ..rag.hybrid import HybridRetriever
from ..rag.reranker import NoOpReranker
from ..rag.validator import PolicyEvidenceValidator
from ..repositories.policy_db import PolicyDatabaseRepository
from ..repositories.qdrant_store import QdrantPolicyRepository
from ..services.answer_service import AnswerService
from ..services.knowledge_service import KnowledgeService
from ..services.retrieval_service import RetrievalService


@dataclass
class ServiceContainer:
    """Holds cached repositories, models, and services per FastAPI app instance."""

    settings: Settings
    policy_db: PolicyDatabaseRepository
    embedding_service: BaseEmbeddingService
    qdrant_store: QdrantPolicyRepository
    bm25_retriever: BM25PolicyRetriever
    hybrid_retriever: HybridRetriever
    validator: PolicyEvidenceValidator
    knowledge_service: KnowledgeService
    retrieval_service: RetrievalService
    answer_service: AnswerService

    def close(self) -> None:
        """Release external connections and local Qdrant file locks cleanly."""
        self.qdrant_store.close()


def build_service_container(
    settings: Settings,
    *,
    embedding_service: BaseEmbeddingService | None = None,
    chat_model: BaseChatModel | None = None,
) -> ServiceContainer:
    """Construct wired Phase 3 repositories, retrievers, and services from Settings."""
    policy_db = PolicyDatabaseRepository(
        settings.resolve_storage_path(settings.SQLITE_DB_PATH)
    )
    emb_service: BaseEmbeddingService = embedding_service or BgeEmbeddingService(
        model_name=settings.EMBEDDING_MODEL,
        expected_dimension=settings.EMBEDDING_DIMENSION,
        device=settings.EMBEDDING_DEVICE,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        query_instruction=settings.BGE_QUERY_INSTRUCTION,
    )
    qdrant_api_key = (
        settings.QDRANT_API_KEY.get_secret_value()
        if settings.QDRANT_API_KEY is not None
        else None
    )
    qdrant_store = QdrantPolicyRepository(
        mode=settings.QDRANT_MODE,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        embedding_service=emb_service,
        local_path=settings.resolve_storage_path(settings.QDRANT_LOCAL_PATH),
        url=settings.QDRANT_URL,
        api_key=qdrant_api_key,
    )
    bm25_retriever = BM25PolicyRetriever(
        index_path=settings.resolve_storage_path(settings.BM25_INDEX_PATH)
    )
    hybrid_retriever = HybridRetriever(
        qdrant_store=qdrant_store,
        bm25_retriever=bm25_retriever,
        reranker=NoOpReranker(),
        default_rrf_k=settings.RRF_K,
        reranking_enabled=settings.RERANKING_ENABLED,
    )
    validator = PolicyEvidenceValidator(policy_db)
    knowledge_service = KnowledgeService(
        policy_db=policy_db,
        qdrant_store=qdrant_store,
        bm25_retriever=bm25_retriever,
        embedding_service=emb_service,
        processed_dir=settings.resolve_path(settings.PROCESSED_DIR),
        structured_dir=settings.resolve_path(settings.STRUCTURED_DIR),
        embedding_batch_size=settings.EMBEDDING_BATCH_SIZE,
    )
    retrieval_service = RetrievalService(
        hybrid_retriever=hybrid_retriever,
        validator=validator,
        settings=settings,
    )
    answer_service = AnswerService(
        retrieval_service=retrieval_service,
        settings=settings,
        chat_model=chat_model,
    )
    return ServiceContainer(
        settings=settings,
        policy_db=policy_db,
        embedding_service=emb_service,
        qdrant_store=qdrant_store,
        bm25_retriever=bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        validator=validator,
        knowledge_service=knowledge_service,
        retrieval_service=retrieval_service,
        answer_service=answer_service,
    )


def validate_production_stores(container: ServiceContainer) -> None:
    """Fail fast in production when required SQLite, Qdrant, or BM25 stores are missing or empty."""
    issues: list[str] = []
    sqlite_canonical_count = 0

    if not container.policy_db.db_path.exists():
        issues.append(f"SQLite database missing at {container.policy_db.db_path}")
    else:
        sqlite_health = container.policy_db.get_health_stats()
        sqlite_canonical_count = int(sqlite_health["details"].get("canonical_clauses", 0))
        if sqlite_health["status"] != "ok" or sqlite_canonical_count <= 0:
            issues.append(
                f"SQLite database at {container.policy_db.db_path} has no seeded policy clauses"
            )

    if container.qdrant_store.mode == "local":
        local_path = container.qdrant_store.local_path
        has_local_store = local_path is not None and (local_path / "collection").exists()
        if not has_local_store:
            issues.append(f"Local Qdrant store missing or uninitialized at {local_path}")
        else:
            qdrant_health = container.qdrant_store.health_check()
            points = int(qdrant_health.get("points_count", 0))
            if qdrant_health["status"] != "ok" or points <= 0:
                issues.append(
                    f"Qdrant collection '{container.qdrant_store.collection_name}' is missing or empty"
                )
    else:
        qdrant_health = container.qdrant_store.health_check()
        points = int(qdrant_health.get("points_count", 0))
        if qdrant_health["status"] != "ok" or points <= 0:
            issues.append(
                f"Qdrant collection '{container.qdrant_store.collection_name}' is unavailable or empty"
            )

    bm25_path = container.bm25_retriever.index_path
    if bm25_path is None or not bm25_path.exists():
        issues.append(f"BM25 index file missing at {bm25_path}")
    else:
        bm25_health = container.bm25_retriever.health_check()
        if bm25_health["status"] != "ok" or int(bm25_health.get("documents_count", 0)) <= 0:
            issues.append(f"BM25 index at {bm25_path} is empty or invalid")

    if issues:
        raise ConfigurationError(
            "Required production knowledge stores are not initialized: "
            + "; ".join(issues)
            + ". Run 'python scripts/run_indexing.py --if-missing' with persistent storage mounted before starting the server.",
            details={
                "sqlite_db_path": str(container.policy_db.db_path),
                "qdrant_path_or_url": (
                    str(container.qdrant_store.local_path)
                    if container.qdrant_store.mode == "local"
                    else container.qdrant_store.url
                ),
                "bm25_index_path": str(bm25_path),
                "sqlite_canonical_clauses": sqlite_canonical_count,
            },
        )


def get_container(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the app-scoped ServiceContainer."""
    return request.app.state.container


def get_knowledge_service(request: Request) -> KnowledgeService:
    """FastAPI dependency providing KnowledgeService."""
    return get_container(request).knowledge_service


def get_retrieval_service(request: Request) -> RetrievalService:
    """FastAPI dependency providing RetrievalService."""
    return get_container(request).retrieval_service


def get_answer_service(request: Request) -> AnswerService:
    """FastAPI dependency providing AnswerService."""
    return get_container(request).answer_service
