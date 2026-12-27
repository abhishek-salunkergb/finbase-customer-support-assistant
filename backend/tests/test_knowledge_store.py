"""Tests for SQLite policy storage, BM25 keyword retrieval, and real BGE + Qdrant integration."""

import json
import math
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ExternalServiceError, NotFoundError
from app.rag.bm25 import BM25PolicyRetriever, tokenize_financial_text
from app.rag.embeddings import BgeEmbeddingService
from app.rag.hybrid import HybridRetriever
from app.rag.reranker import NoOpReranker
from app.repositories.policy_db import PolicyDatabaseRepository
from app.repositories.qdrant_store import QdrantPolicyRepository


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _seed_temp_db(tmp_path: Path) -> PolicyDatabaseRepository:
    root = _project_root()
    repo = PolicyDatabaseRepository(tmp_path / "test_finbase.db")
    repo.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )
    return repo


def test_sqlite_seeding_and_idempotency(tmp_path: Path) -> None:
    """Seeding SQLite from structured ingestion artifacts populates exact counts and is idempotent."""
    root = _project_root()
    repo = PolicyDatabaseRepository(tmp_path / "test_policies.db")

    first = repo.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )
    second = repo.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )

    assert first["documents_seeded"] == 6
    assert first["total_clauses_seeded"] == 1829
    assert first["canonical_clauses"] == 326
    assert first["financial_values_seeded"] == 1256
    assert first["conflicts_seeded"] == 6
    assert first["quality_issues_seeded"] == 189
    assert second == first

    health = repo.get_health_stats()
    assert health["status"] == "ok"
    assert health["details"]["documents"] == 6
    assert health["details"]["canonical_clauses"] == 326
    repo.engine.dispose()


def test_sqlite_preserves_quarantined_values_conflicts_and_provenance(tmp_path: Path) -> None:
    """Quarantined amounts keep amount=None, conflicts stay unresolved, provenance remains intact."""
    repo = _seed_temp_db(tmp_path)
    try:
        sav_clause = repo.get_clause_detail("FB-POL-SAV-2026-V3-CL-0236")
        assert sav_clause.is_uncertain is True
        assert sav_clause.document_code == "FB-POL-SAV-2026-V3"
        assert sav_clause.page_number == 2
        assert any(
            fv.original_value == "I5,00,0" and fv.is_uncertain and fv.amount is None
            for fv in sav_clause.financial_values
        )

        pl_clause = repo.get_clause_detail("FB-POL-PL-2026-V4-CL-0303")
        assert pl_clause.is_uncertain is True
        assert pl_clause.document_code == "FB-POL-PL-2026-V4"
        assert pl_clause.page_number == 9
        assert any(
            fv.original_value == "I1,00,0" and fv.is_uncertain and fv.amount is None
            for fv in pl_clause.financial_values
        )

        conflicts = repo.get_all_conflicts()
        assert len(conflicts) == 6
        assert all(c.resolution_status == "unresolved" for c in conflicts)

        with pytest.raises(NotFoundError):
            repo.get_clause_detail("DOES-NOT-EXIST-CL-9999")
        with pytest.raises(NotFoundError):
            repo.get_document_detail("DOES-NOT-EXIST-DOC")
    finally:
        repo.engine.dispose()


def test_sqlite_canonical_filtering(tmp_path: Path) -> None:
    """Canonical clauses filter accurately by document_code, section_number, and clause_type."""
    repo = _seed_temp_db(tmp_path)
    try:
        pay_clauses = repo.get_canonical_clauses(document_id="FB-SOP-PAY-2026-V4")
        assert len(pay_clauses) == 39
        assert all(c.document.document_code == "FB-SOP-PAY-2026-V4" for c in pay_clauses)

        pay_sla = repo.get_canonical_clauses(
            document_id="FB-SOP-PAY-2026-V4",
            section_number="21",
            clause_type="sla_row",
        )
        assert len(pay_sla) == 6
    finally:
        repo.engine.dispose()


def test_financial_tokenization_preserves_domain_tokens() -> None:
    """Financial tokenizer preserves T+2, UPI, APR, GST, FOIR, percentages, and amounts."""
    text = (
        "Under FB-SOP-PAY-2026-V4, T+2 UPI reversal delay pays ₹100; "
        "APR 3.49%, 18% GST, FOIR <= 55%, SAV-OPS-401 limit ₹1,00,000, Form 15G/15H & 2FA."
    )
    tokens = tokenize_financial_text(text)

    for expected in (
        "fb-sop-pay-2026-v4",
        "t+2",
        "upi",
        "apr",
        "3.49%",
        "18%",
        "gst",
        "foir",
        "55%",
        "sav-ops-401",
        "1,00,000",
        "100000",
        "15g",
        "15h",
        "2fa",
    ):
        assert expected in tokens


def test_bm25_independent_search_filtering_and_persistence(tmp_path: Path) -> None:
    """BM25 builds, searches independently of Qdrant, filters, persists, and detects tampering."""
    repo = _seed_temp_db(tmp_path)
    try:
        canonical = repo.get_canonical_clauses()
        bm25_path = tmp_path / "bm25_test.json"
        bm25 = BM25PolicyRetriever(index_path=bm25_path)
        build_stats = bm25.build_index(canonical, save=True)

        assert build_stats["bm25_documents_count"] == 326
        assert bm25_path.exists()

        hits = bm25.search("NPCI response code U69 timeout", top_k=5)
        assert any(h["clause_id"] == "FB-SOP-PAY-2026-V4-CL-0234" for h in hits)
        assert hits[0]["bm25_rank"] == 1
        assert hits[0]["bm25_score"] > 0

        filtered = bm25.search(
            "₹1,00,000 daily UPI limit",
            top_k=5,
            document_filter="FB-POL-SAV-2026-V3",
        )
        assert filtered
        assert all(h["metadata"]["document_code"] == "FB-POL-SAV-2026-V3" for h in filtered)

        reloaded = BM25PolicyRetriever(index_path=bm25_path)
        assert reloaded.load_index() is True
        assert reloaded.documents_count == 326

        payload = json.loads(bm25_path.read_text(encoding="utf-8"))
        payload["corpus_sha256"] = "0" * 64
        bm25_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ConfigurationError):
            BM25PolicyRetriever(index_path=bm25_path).load_index()
    finally:
        repo.engine.dispose()


def test_settings_resolve_path_works_cleanly() -> None:
    """Settings.resolve_path resolves relative repository paths cleanly across platforms."""
    settings = Settings(_env_file=None, ENVIRONMENT="test")
    resolved = settings.resolve_path("data/structured/policy_records.json")
    assert resolved.is_absolute()
    assert resolved.exists()


def test_real_bge_embeddings_and_qdrant_lifecycle(tmp_path: Path) -> None:
    """Verify BAAI/bge-small-en-v1.5 dimensions, normalization, Qdrant guards, and hybrid search."""
    root = _project_root()
    bge = BgeEmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=384,
        device="cpu",
        batch_size=32,
    )

    doc_vecs = bge.embed_documents(
        [
            "Standard Daily UPI Limit is Rs 1,00,000 per calendar day.",
            "Premature FD closure within 7 days earns zero interest.",
        ]
    )
    query_vec = bge.embed_query("What is the daily UPI limit?")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in doc_vecs[0])), 1.0, rel_tol=1e-3)
    assert math.isclose(math.sqrt(sum(x * x for x in query_vec)), 1.0, rel_tol=1e-3)

    policy_db = PolicyDatabaseRepository(tmp_path / "integration.db")
    policy_db.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )
    subset = policy_db.get_canonical_clauses(document_id="FB-SOP-PAY-2026-V4")
    assert len(subset) == 39

    qdrant = QdrantPolicyRepository(
        mode="local",
        collection_name="integration_bge_test",
        embedding_service=bge,
        local_path=tmp_path / "qdrant",
    )
    try:
        stats_1 = qdrant.upsert_canonical_clauses(subset, batch_size=32)
        assert stats_1["embeddings_generated"] == 39
        assert stats_1["qdrant_points_count"] == 39

        stats_2 = qdrant.upsert_canonical_clauses(subset, batch_size=32)
        assert stats_2["embeddings_generated"] == 0
        assert stats_2["embeddings_reused"] == 39
        assert stats_2["qdrant_points_count"] == 39

        bm25 = BM25PolicyRetriever(index_path=tmp_path / "bm25.json")
        bm25.build_index(subset, save=True)
        hybrid = HybridRetriever(
            qdrant_store=qdrant,
            bm25_retriever=bm25,
            reranker=NoOpReranker(),
            default_rrf_k=60,
            reranking_enabled=False,
        )
        out = hybrid.search("What is the 24 hour cooling limit after resetting UPI PIN?", top_k=5)
        returned_ids = [c.clause_id for c in out.candidates]
        assert any(
            cid in returned_ids
            for cid in (
                "FB-SOP-PAY-2026-V4-CL-0004",
                "FB-SOP-PAY-2026-V4-CL-0005",
                "FB-SOP-PAY-2026-V4-CL-0134",
            )
        )
    finally:
        qdrant.close()

    mismatched_emb = BgeEmbeddingService(
        model_name="different-model-name",
        expected_dimension=512,
        device="cpu",
    )
    mismatched_qdrant = QdrantPolicyRepository(
        mode="local",
        collection_name="integration_bge_test",
        embedding_service=mismatched_emb,
        local_path=tmp_path / "qdrant",
    )
    try:
        with pytest.raises(ConfigurationError):
            mismatched_qdrant.ensure_collection(rebuild=False)
    finally:
        mismatched_qdrant.close()
        policy_db.engine.dispose()


def test_invalid_embedding_model_raises_explicit_error() -> None:
    """Missing/invalid embedding model name raises ExternalServiceError rather than fake fallback."""
    bad = BgeEmbeddingService(
        model_name="nonexistent-org/definitely-missing-finbase-model-xyz",
        expected_dimension=384,
        device="cpu",
    )
    with pytest.raises(ExternalServiceError):
        bad.embed_query("test")
