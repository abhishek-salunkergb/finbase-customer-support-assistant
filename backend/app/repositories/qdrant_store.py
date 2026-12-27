"""Qdrant vector store repository backed by LangChain QdrantVectorStore."""

import json
from pathlib import Path
import shutil
from typing import Any, Literal
import uuid

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

from ..core.exceptions import ConfigurationError, ExternalServiceError
from ..core.logging import get_logger
from ..models.database import PolicyClauseORM
from ..rag.embeddings import BaseEmbeddingService

logger = get_logger(__name__)


def clause_id_to_point_uuid(clause_id: str) -> str:
    """Convert a stable clause_id into a deterministic UUID5 string for Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"finbase:{clause_id}"))


def _build_searchable_document_text(clause: PolicyClauseORM) -> str:
    """Construct clean document text for semantic embedding without modifying original_text."""
    parts = [
        f"[{clause.document.document_code} | Section {clause.section_number}: {clause.section_title}]",
    ]
    if clause.topic and clause.topic.lower() not in clause.normalized_text.lower():
        parts.append(f"Topic: {clause.topic}")
    parts.append(clause.normalized_text)
    return "\n".join(parts)


class QdrantPolicyRepository:
    """Manages Qdrant collection lifecycle, validation, LangChain upserts, and dense search."""

    def __init__(
        self,
        *,
        mode: Literal["local", "server", "memory"],
        collection_name: str,
        embedding_service: BaseEmbeddingService,
        local_path: Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.mode = mode
        self.collection_name = collection_name
        self.embedding_service = embedding_service
        self.local_path = local_path
        self.url = url
        self.api_key = api_key
        self._client: QdrantClient | None = None
        self._vector_store: QdrantVectorStore | None = None

    @property
    def _meta_file_path(self) -> Path | None:
        if self.mode == "local" and self.local_path is not None:
            return self.local_path / f"{self.collection_name}_meta.json"
        return None

    def _get_client(self) -> QdrantClient:
        if self._client is not None:
            return self._client
        if self.mode == "memory":
            self._client = QdrantClient(location=":memory:")
        elif self.mode == "local":
            if self.local_path is None:
                raise ConfigurationError("QDRANT_LOCAL_PATH is required when QDRANT_MODE='local'.")
            self.local_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self.local_path))
        else:
            if not self.url:
                raise ConfigurationError("QDRANT_URL is required when QDRANT_MODE='server'.")
            self._client = QdrantClient(url=self.url, api_key=self.api_key)
        return self._client

    def close(self) -> None:
        """Close underlying Qdrant client cleanly (important for local file lock release)."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._vector_store = None

    def _read_collection_meta(self) -> dict[str, Any] | None:
        meta_path = self._meta_file_path
        if meta_path and meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def _write_collection_meta(self) -> None:
        meta_path = self._meta_file_path
        if meta_path is not None:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(
                    {
                        "collection_name": self.collection_name,
                        "embedding_model": self.embedding_service.model_name,
                        "embedding_dimension": self.embedding_service.expected_dimension,
                        "distance": "Cosine",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    def _purge_local_collection(self) -> None:
        """Delete persisted local collection state safely even if partially corrupted."""
        if self.mode != "local" or self.local_path is None:
            return
        self.close()
        collection_dir = self.local_path / "collection" / self.collection_name
        if collection_dir.exists():
            shutil.rmtree(collection_dir, ignore_errors=False)
        meta_file = self._meta_file_path
        if meta_file is not None and meta_file.exists():
            meta_file.unlink()
        qdrant_meta_path = self.local_path / "meta.json"
        if qdrant_meta_path.exists():
            try:
                qdrant_meta = json.loads(qdrant_meta_path.read_text(encoding="utf-8"))
                collections = qdrant_meta.get("collections")
                if isinstance(collections, dict) and self.collection_name in collections:
                    del collections[self.collection_name]
                    qdrant_meta_path.write_text(json.dumps(qdrant_meta), encoding="utf-8")
            except (json.JSONDecodeError, OSError):
                qdrant_meta_path.unlink(missing_ok=True)

    def ensure_collection(self, *, rebuild: bool = False) -> None:
        """Create or validate Qdrant collection without silently replacing incompatible schemas."""
        expected_dim = self.embedding_service.expected_dimension
        if rebuild and self.mode == "local" and self.local_path is not None:
            logger.warning(
                "Rebuilding local Qdrant collection",
                extra={"collection_name": self.collection_name},
            )
            self._purge_local_collection()

        client = self._get_client()
        exists = client.collection_exists(self.collection_name)

        if exists and rebuild:
            logger.warning(
                "Rebuilding Qdrant collection",
                extra={"collection_name": self.collection_name},
            )
            client.delete_collection(self.collection_name)
            self._vector_store = None
            exists = False

        if exists:
            info = client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            actual_size: int | None = None
            actual_distance: Any = None
            if isinstance(vectors_cfg, models.VectorParams):
                actual_size = vectors_cfg.size
                actual_distance = vectors_cfg.distance
            elif isinstance(vectors_cfg, dict) and "" in vectors_cfg:
                actual_size = vectors_cfg[""].size
                actual_distance = vectors_cfg[""].distance

            if actual_size != expected_dim:
                raise ConfigurationError(
                    f"Existing Qdrant collection '{self.collection_name}' has incompatible dimension "
                    f"{actual_size} (expected {expected_dim}). Pass rebuild=True to recreate it.",
                    details={
                        "collection_name": self.collection_name,
                        "actual_dimension": actual_size,
                        "expected_dimension": expected_dim,
                    },
                )
            if actual_distance != models.Distance.COSINE:
                raise ConfigurationError(
                    f"Existing Qdrant collection '{self.collection_name}' uses distance {actual_distance} "
                    "instead of Cosine. Pass rebuild=True to recreate it."
                )

            meta = self._read_collection_meta()
            if meta and meta.get("embedding_model") not in {None, self.embedding_service.model_name}:
                raise ConfigurationError(
                    f"Existing Qdrant collection '{self.collection_name}' was indexed with "
                    f"'{meta.get('embedding_model')}', not '{self.embedding_service.model_name}'. "
                    "Pass rebuild=True to re-index safely."
                )
            return

        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=expected_dim,
                distance=models.Distance.COSINE,
            ),
        )
        self._write_collection_meta()
        logger.info(
            "Created Qdrant collection",
            extra={
                "collection_name": self.collection_name,
                "dimension": expected_dim,
                "distance": "Cosine",
            },
        )

    def _get_vector_store(self) -> QdrantVectorStore:
        if self._vector_store is not None:
            return self._vector_store
        self.ensure_collection(rebuild=False)
        self._vector_store = QdrantVectorStore(
            client=self._get_client(),
            collection_name=self.collection_name,
            embedding=self.embedding_service,
            retrieval_mode=RetrievalMode.DENSE,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=True,
        )
        return self._vector_store

    def _existing_point_hashes(self, point_ids: list[str]) -> dict[str, str]:
        """Fetch existing normalized_sha256 payloads for deterministic incremental upsert."""
        client = self._get_client()
        if not point_ids or not client.collection_exists(self.collection_name):
            return {}
        existing: dict[str, str] = {}
        batch_size = 100
        for i in range(0, len(point_ids), batch_size):
            batch_ids = point_ids[i : i + batch_size]
            records = client.retrieve(
                collection_name=self.collection_name,
                ids=batch_ids,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                meta = payload.get("metadata", {})
                sha = meta.get("normalized_sha256")
                if isinstance(sha, str):
                    existing[str(rec.id)] = sha
        return existing

    def upsert_canonical_clauses(
        self,
        clauses: list[PolicyClauseORM],
        *,
        rebuild: bool = False,
        batch_size: int = 32,
    ) -> dict[str, int]:
        """Idempotently upsert canonical policy clauses via LangChain QdrantVectorStore."""
        self.ensure_collection(rebuild=rebuild)
        vector_store = self._get_vector_store()

        point_ids = [clause_id_to_point_uuid(c.clause_id) for c in clauses]
        existing_hashes = {} if rebuild else self._existing_point_hashes(point_ids)

        docs_to_upsert: list[Document] = []
        ids_to_upsert: list[str] = []
        reused = 0

        for cl, pid in zip(clauses, point_ids, strict=True):
            if existing_hashes.get(pid) == cl.normalized_sha256:
                reused += 1
                continue
            conf_ids = json.loads(cl.conflict_ids_json or "[]")
            docs_to_upsert.append(
                Document(
                    page_content=_build_searchable_document_text(cl),
                    metadata={
                        "document_id": cl.document_id,
                        "document_code": cl.document.document_code,
                        "document_title": cl.document.document_title,
                        "clause_id": cl.clause_id,
                        "section_number": cl.section_number,
                        "section_title": cl.section_title,
                        "clause_type": cl.clause_type,
                        "page_number": cl.page_number,
                        "effective_date": cl.effective_date or "",
                        "is_uncertain": cl.is_uncertain,
                        "quality_status": cl.quality_status,
                        "has_conflict": bool(conf_ids),
                        "conflict_ids": conf_ids,
                        "normalized_sha256": cl.normalized_sha256,
                    },
                )
            )
            ids_to_upsert.append(pid)

        for start in range(0, len(docs_to_upsert), batch_size):
            batch_docs = docs_to_upsert[start : start + batch_size]
            batch_ids = ids_to_upsert[start : start + batch_size]
            vector_store.add_documents(documents=batch_docs, ids=batch_ids)

        self._write_collection_meta()
        stats = self.get_collection_stats()
        return {
            "embeddings_generated": len(docs_to_upsert),
            "embeddings_reused": reused,
            "qdrant_points_count": stats["points_count"],
        }

    @staticmethod
    def _build_filter(
        *,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        if document_filter:
            must.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="metadata.document_id",
                            match=models.MatchValue(value=document_filter),
                        ),
                        models.FieldCondition(
                            key="metadata.document_code",
                            match=models.MatchValue(value=document_filter),
                        ),
                    ]
                )
            )
        if section_filter:
            must.append(
                models.FieldCondition(
                    key="metadata.section_number",
                    match=models.MatchValue(value=section_filter),
                )
            )
        if clause_type_filter:
            must.append(
                models.FieldCondition(
                    key="metadata.clause_type",
                    match=models.MatchValue(value=clause_type_filter),
                )
            )
        if effective_date_filter:
            must.append(
                models.FieldCondition(
                    key="metadata.effective_date",
                    match=models.MatchValue(value=effective_date_filter),
                )
            )
        return models.Filter(must=must) if must else None

    def search_dense(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_filter: str | None = None,
        section_filter: str | None = None,
        clause_type_filter: str | None = None,
        effective_date_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run dense cosine similarity search via LangChain QdrantVectorStore."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            raise ExternalServiceError(
                f"Qdrant collection '{self.collection_name}' is not initialized. Run /api/v1/knowledge/index first."
            )

        vector_store = self._get_vector_store()
        qdrant_filter = self._build_filter(
            document_filter=document_filter,
            section_filter=section_filter,
            clause_type_filter=clause_type_filter,
            effective_date_filter=effective_date_filter,
        )
        scored_docs = vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=qdrant_filter,
        )
        results: list[dict[str, Any]] = []
        for rank, (doc, score) in enumerate(scored_docs, start=1):
            meta = dict(doc.metadata)
            results.append(
                {
                    "clause_id": meta["clause_id"],
                    "dense_score": float(score),
                    "dense_rank": rank,
                    "metadata": meta,
                }
            )
        return results

    def get_collection_stats(self) -> dict[str, Any]:
        """Return collection existence, point count, and vector configuration."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return {
                "exists": False,
                "collection_name": self.collection_name,
                "points_count": 0,
                "meta": self._read_collection_meta(),
            }
        info = client.get_collection(self.collection_name)
        return {
            "exists": True,
            "collection_name": self.collection_name,
            "points_count": int(info.points_count or 0),
            "collection_status": str(info.status),
            "meta": self._read_collection_meta(),
        }

    def health_check(self) -> dict[str, Any]:
        """Return Qdrant readiness summary."""
        try:
            stats = self.get_collection_stats()
            return {
                "status": "ok" if stats["exists"] else "not_initialized",
                **stats,
            }
        except Exception as exc:
            return {
                "status": "error",
                "collection_name": self.collection_name,
                "points_count": 0,
                "error": str(exc),
            }
