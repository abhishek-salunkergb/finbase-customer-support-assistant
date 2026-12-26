"""API tests for knowledge management, indexing consistency, and retrieval search endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import DeterministicTestEmbeddings


def _isolated_settings(tmp_path: Path) -> Settings:
    root = Path(__file__).resolve().parents[2]
    return Settings(
        _env_file=None,
        ENVIRONMENT="test",
        LOG_FORMAT="json",
        QDRANT_MODE="local",
        QDRANT_LOCAL_PATH=str(tmp_path / "qdrant"),
        SQLITE_DB_PATH=str(tmp_path / "finbase.db"),
        BM25_INDEX_PATH=str(tmp_path / "bm25.json"),
        PROCESSED_DIR=str(root / "data" / "processed"),
        STRUCTURED_DIR=str(root / "data" / "structured"),
        EMBEDDING_MODEL="test-deterministic-hash-384",
        EMBEDDING_DIMENSION=384,
        RERANKING_ENABLED=False,
    )


def test_knowledge_lifecycle_and_three_store_consistency(tmp_path: Path) -> None:
    """Health, idempotent indexing, 3-store parity, document lookup, and clause details work cleanly."""
    app = create_app(
        settings=_isolated_settings(tmp_path),
        embedding_service=DeterministicTestEmbeddings(),
    )

    with TestClient(app) as client:
        pre_health = client.get("/api/v1/knowledge/health")
        assert pre_health.status_code == 200
        pre_body = pre_health.json()
        assert pre_body["indexed_clause_count"] == 0
        assert pre_body["qdrant_status"] == "not_initialized"
        assert pre_body["bm25_status"] == "not_initialized"

        idx_1 = client.post("/api/v1/knowledge/index", json={"rebuild": False})
        assert idx_1.status_code == 200
        idx_1_body = idx_1.json()
        assert idx_1_body["documents_seeded"] == 6
        assert idx_1_body["total_clauses_seeded"] == 1829
        assert idx_1_body["canonical_clauses_indexed"] == 326
        assert idx_1_body["qdrant_points_count"] == 326
        assert idx_1_body["bm25_documents_count"] == 326
        assert idx_1_body["consistency_verified"] is True

        # Idempotent repeat run reuses all embeddings cleanly
        idx_2 = client.post("/api/v1/knowledge/index", json={"rebuild": False})
        assert idx_2.status_code == 200
        assert idx_2.json()["embeddings_generated"] == 0
        assert idx_2.json()["embeddings_reused"] == 326
        assert idx_2.json()["qdrant_points_count"] == 326

        # Verify exact canonical clause ID set equality across SQLite, Qdrant, and BM25
        container = app.state.container
        sqlite_canon = {c.clause_id for c in container.policy_db.get_canonical_clauses()}
        bm25_ids = {rec.clause_id for rec in container.bm25_retriever._records}
        points, _ = container.qdrant_store._get_client().scroll(
            collection_name=app.state.settings.QDRANT_COLLECTION_NAME,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        qdrant_ids = {p.payload["metadata"]["clause_id"] for p in points}
        assert len(sqlite_canon) == 326
        assert sqlite_canon == bm25_ids == qdrant_ids

        post_health = client.get("/api/v1/knowledge/health")
        assert post_health.status_code == 200
        assert post_health.json()["sqlite_status"] == "ok"
        assert post_health.json()["qdrant_status"] == "ok"
        assert post_health.json()["bm25_status"] == "ok"
        assert post_health.json()["indexed_clause_count"] == 326

        assert client.get("/api/v1/knowledge/documents").json()["count"] == 6
        doc_detail = client.get("/api/v1/knowledge/documents/FB-POL-PL-2026-V4")
        assert doc_detail.status_code == 200
        assert doc_detail.json()["document"]["canonical_clauses"] == 70
        assert client.get("/api/v1/knowledge/documents/UNKNOWN-DOC").status_code == 404

        clause_detail = client.get("/api/v1/knowledge/clauses/FB-POL-PL-2026-V4-CL-0303")
        assert clause_detail.status_code == 200
        c_body = clause_detail.json()
        assert c_body["is_uncertain"] is True
        assert any(
            fv["original_value"] == "I1,00,0" and fv["amount"] is None
            for fv in c_body["financial_values"]
        )
        assert client.get("/api/v1/knowledge/clauses/NOPE-CL-1").status_code == 404


def test_retrieval_search_endpoint_filters_conflicts_uncertainty_and_validation(
    tmp_path: Path,
) -> None:
    """POST /api/v1/retrieval/search enforces filters, conflicts, EVAL-048 uncertainty, and 422s."""
    app = create_app(
        settings=_isolated_settings(tmp_path),
        embedding_service=DeterministicTestEmbeddings(),
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200

        # Filtered conflict search
        resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "What is the mandate registration fee range for personal loans?",
                "top_k": 5,
                "document_filter": "FB-POL-PL-2026-V4",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["metadata"]["reranking_applied"] is False
        assert body["metadata"]["filters_applied"] == {"document": "FB-POL-PL-2026-V4"}
        assert body["metadata"]["has_any_conflict"] is True
        assert all(item["document_code"] == "FB-POL-PL-2026-V4" for item in body["results"])

        # Cross-document EVAL-048 surfaces quarantined savings contactless clause
        cross_resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "Compare contactless payment limits on FinBase credit cards versus savings debit cards.",
                "top_k": 5,
            },
        )
        assert cross_resp.status_code == 200
        assert cross_resp.json()["metadata"]["has_any_uncertainty"] is True
        assert any(
            item["clause_id"] == "FB-POL-SAV-2026-V3-CL-0236"
            for item in cross_resp.json()["results"]
        )

        # Missing TOC section warning
        missing_resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "Electronic Fund Transfer Limits and Cutoff Times for NEFT",
                "top_k": 5,
            },
        )
        assert missing_resp.status_code == 200
        assert any(
            w["document_code"] == "FB-POL-SAV-2026-V3" and w["section_number"] == "22"
            for w in missing_resp.json()["metadata"]["missing_section_warnings"]
        )

        # Validation errors
        assert client.post("/api/v1/retrieval/search", json={"query": "   ", "top_k": 5}).status_code == 422
        assert client.post("/api/v1/retrieval/search", json={"query": "UPI limit", "top_k": 0}).status_code == 422


def test_concurrent_indexing_returns_409(tmp_path: Path) -> None:
    """Concurrent /knowledge/index requests fail cleanly with HTTP 409."""
    app = create_app(
        settings=_isolated_settings(tmp_path),
        embedding_service=DeterministicTestEmbeddings(),
    )
    with TestClient(app) as client:
        lock = app.state.container.knowledge_service._index_lock
        lock.acquire()
        try:
            resp = client.post("/api/v1/knowledge/index", json={"rebuild": False})
            assert resp.status_code == 409
            assert resp.json()["error_code"] == "INDEXING_IN_PROGRESS"
        finally:
            lock.release()
