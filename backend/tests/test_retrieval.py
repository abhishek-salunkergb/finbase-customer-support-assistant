"""Tests for Hybrid RRF, LangChain retriever, policy safety validation, and evaluation metrics."""

import math
from pathlib import Path

from langchain_core.documents import Document

from app.evaluation.metrics import (
    QueryMetricScores,
    aggregate_by_category,
    aggregate_metric_scores,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.rag.bm25 import BM25PolicyRetriever
from app.rag.hybrid import (
    FinBaseLangChainRetriever,
    HybridRetriever,
    normalize_search_query,
    reciprocal_rank_fusion,
)
from app.rag.reranker import FusedCandidate, NoOpReranker
from app.rag.validator import PolicyEvidenceValidator
from app.repositories.policy_db import PolicyDatabaseRepository
from app.repositories.qdrant_store import QdrantPolicyRepository
from tests.conftest import DeterministicTestEmbeddings


def _setup_hybrid_stack(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    policy_db = PolicyDatabaseRepository(tmp_path / "db.sqlite")
    policy_db.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )
    canonical = policy_db.get_canonical_clauses()

    qdrant = QdrantPolicyRepository(
        mode="memory",
        collection_name="test_finbase_clauses",
        embedding_service=DeterministicTestEmbeddings(dim=384),
    )
    qdrant.upsert_canonical_clauses(canonical, batch_size=64)

    bm25 = BM25PolicyRetriever(index_path=tmp_path / "bm25.json")
    bm25.build_index(canonical, save=True)

    hybrid = HybridRetriever(
        qdrant_store=qdrant,
        bm25_retriever=bm25,
        reranker=NoOpReranker(),
        default_rrf_k=60,
        reranking_enabled=False,
    )
    validator = PolicyEvidenceValidator(policy_db)
    return policy_db, qdrant, hybrid, validator


def test_reciprocal_rank_fusion_math_and_tie_breaking() -> None:
    """RRF calculates exact sum(1 / (k + rank)), merges duplicates, and tie-breaks cleanly."""
    dense = [
        {"clause_id": "C-B", "dense_rank": 1, "dense_score": 0.90},
        {"clause_id": "C-A", "dense_rank": 2, "dense_score": 0.85},
    ]
    bm25 = [
        {"clause_id": "C-A", "bm25_rank": 1, "bm25_score": 12.0},
        {"clause_id": "C-C", "bm25_rank": 2, "bm25_score": 8.0},
    ]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60)
    assert [c.clause_id for c in fused] == ["C-A", "C-B", "C-C"]

    ca = fused[0]
    expected_ca = (1.0 / 62.0) + (1.0 / 61.0)
    assert math.isclose(ca.rrf_score, expected_ca, rel_tol=1e-9)
    assert ca.dense_score == 0.85
    assert ca.bm25_score == 12.0
    assert ca.retrieval_methods == ["dense", "bm25"]

    tied = reciprocal_rank_fusion(
        [
            {"clause_id": "Z-1", "dense_rank": 1, "dense_score": 0.5},
            {"clause_id": "A-1", "dense_rank": 1, "dense_score": 0.5},
        ],
        [],
        rrf_k=60,
    )
    assert [c.clause_id for c in tied] == ["A-1", "Z-1"]


def test_query_normalization_fixes_unambiguous_rupee_prefix() -> None:
    """Query normalization converts unambiguous I1,000 currency tokens without harming words."""
    assert (
        normalize_search_query("  What is   limit I1,00,000  for UPI? ")
        == "What is limit ₹1,00,000 for UPI?"
    )
    assert normalize_search_query("I want section II info") == "I want section II info"


def test_all_six_conflicts_expand_from_single_hit(tmp_path: Path) -> None:
    """Every unresolved conflict surfaces its contradictory counterpart when only one clause is hit."""
    policy_db = PolicyDatabaseRepository(tmp_path / "conf.db")
    root = Path(__file__).resolve().parents[2]
    policy_db.seed_from_phase2_artifacts(
        processed_dir=root / "data" / "processed",
        structured_dir=root / "data" / "structured",
    )
    validator = PolicyEvidenceValidator(policy_db)
    try:
        conflicts = policy_db.get_all_conflicts()
        assert len(conflicts) == 6
        assert all(c.resolution_status == "unresolved" for c in conflicts)

        single_hits = [
            ("FB-SOP-PAY-2026-V4-CL-0009", "CONF-PAY-SLA-001", "FB-SOP-PAY-2026-V4-CL-0299"),
            ("FB-POL-CC-2026-V5-CL-0007", "CONF-CC-WAIVER-001", "FB-POL-CC-2026-V5-CL-0144"),
            ("FB-POL-SAV-2026-V3-CL-0011", "CONF-SAV-ATM-GST-001", "FB-POL-SAV-2026-V3-CL-0306"),
            ("FB-POL-PL-2026-V4-CL-0019", "CONF-PL-MANDATE-001", "FB-POL-PL-2026-V4-CL-0295"),
            ("FB-POL-PL-2026-V4-CL-0027", "CONF-PL-FORECLOSURE-001", "FB-POL-PL-2026-V4-CL-0299"),
            ("FB-POL-KYC-SEC-2026-V5-CL-0032", "CONF-KYC-2FA-001", "FB-POL-KYC-SEC-2026-V5-CL-0138"),
        ]

        for trigger_id, conf_id, required_sibling_id in single_hits:
            items, _ = validator.validate_and_enrich(
                "policy check",
                [
                    FusedCandidate(
                        clause_id=trigger_id,
                        rrf_score=0.03,
                        dense_score=0.85,
                        dense_rank=1,
                        retrieval_methods=["dense"],
                    )
                ],
                expand_conflicts=True,
            )
            by_id = {item.clause_id: item for item in items}
            assert trigger_id in by_id
            assert required_sibling_id in by_id
            assert conf_id in by_id[trigger_id].conflict_ids
            assert conf_id in by_id[required_sibling_id].conflict_ids
            assert by_id[required_sibling_id].retrieval_methods == ["conflict_expansion"]
    finally:
        policy_db.engine.dispose()


def test_hybrid_retriever_missing_sections_quarantine_and_langchain_adapter(
    tmp_path: Path,
) -> None:
    """Hybrid search, missing-section warnings, quarantined topic lookup, and LangChain adapter work."""
    policy_db, qdrant, hybrid, validator = _setup_hybrid_stack(tmp_path)
    try:
        # 1. Missing TOC section warning without fabricated content
        out = hybrid.search(
            "Show the Reward Points Accrual and Redemption Matrix",
            top_k=5,
            dense_top_k=15,
            bm25_top_k=15,
        )
        assert out.reranking_applied is False
        assert out.reranker_name is None
        _, missing_warnings = validator.validate_and_enrich(out.normalized_query, out.candidates)
        assert any(
            w.document_code == "FB-POL-CC-2026-V5" and w.section_number == "22"
            for w in missing_warnings
        )

        # 2. EVAL-048 quarantined contactless value surfaces even when missed from top-k
        eval_048_items, _ = validator.validate_and_enrich(
            "Compare contactless payment limits on FinBase credit cards versus savings debit cards.",
            [
                FusedCandidate(
                    clause_id="FB-POL-CC-2026-V5-CL-0024",
                    rrf_score=0.03,
                    dense_score=0.82,
                    dense_rank=1,
                    retrieval_methods=["dense", "bm25"],
                )
            ],
        )
        sav_q = next(i for i in eval_048_items if i.clause_id == "FB-POL-SAV-2026-V3-CL-0236")
        assert sav_q.is_uncertain is True
        assert sav_q.retrieval_methods == ["quarantined_lookup"]
        assert any(
            fv.original_value == "I5,00,0" and fv.is_uncertain and fv.amount is None
            for fv in sav_q.financial_values
        )

        # 3. Loan cancellation fee quarantined value surfaces when missed from top-k
        cancel_items, _ = validator.validate_and_enrich(
            "What is the loan cancellation fee on a FinBase personal loan?", []
        )
        assert any(
            i.clause_id == "FB-POL-PL-2026-V4-CL-0303"
            and i.is_uncertain
            and any(fv.original_value == "I1,00,0" and fv.amount is None for fv in i.financial_values)
            for i in cancel_items
        )

        # 4. Unrelated queries do not leak irrelevant quarantined warnings
        for unrelated_q, doc_filter in (
            ("What is the standard daily UPI transaction limit?", None),
            ("How long does failed UPI debit reversal take?", None),
            ("What is the contactless limit on a FinBase Neo credit card?", "FB-POL-CC-2026-V5"),
            ("What is the contactless limit on a FinBase Neo credit card?", None),
        ):
            clean_items, clean_missing = validator.validate_and_enrich(
                unrelated_q, [], document_filter=doc_filter
            )
            assert clean_items == []
            assert clean_missing == []

        # 5. LangChain BaseRetriever + independent Dense/BM25 work
        lc_retriever = FinBaseLangChainRetriever(
            hybrid_retriever=hybrid, policy_db=policy_db, top_k=3
        )
        docs = lc_retriever.invoke("NPCI response code U69")
        assert len(docs) >= 1
        assert all(isinstance(d, Document) for d in docs)
        assert {"clause_id", "page_number", "rrf_score"} <= set(docs[0].metadata.keys())

        assert len(hybrid.search_dense_only("UPI daily limit", top_k=3)) == 3
        assert len(hybrid.search_bm25_only("UPI daily limit", top_k=3)) >= 1
    finally:
        qdrant.close()
        policy_db.engine.dispose()


def test_ir_metric_calculations_match_exact_formulas() -> None:
    """Metric helpers compute exact Recall@k, Precision@k, MRR, and graded nDCG@k."""
    retrieved = ["D2", "D4", "D1", "D5", "D3"]
    grades = {"D1": 2.0, "D3": 1.0}
    relevant = {"D1", "D3"}

    assert math.isclose(recall_at_k(retrieved, relevant, 5), 1.0)
    assert math.isclose(recall_at_k(retrieved, relevant, 2), 0.0)
    assert math.isclose(precision_at_k(retrieved, relevant, 5), 2.0 / 5.0)
    assert math.isclose(reciprocal_rank(retrieved, relevant, 5), 1.0 / 3.0)

    expected_dcg = (3.0 / math.log2(4)) + (1.0 / math.log2(6))
    expected_idcg = (3.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(ndcg_at_k(retrieved, grades, 5), expected_dcg / expected_idcg, rel_tol=1e-9)

    sample = [
        QueryMetricScores(
            query_id="Q1",
            category="cat_a",
            method="hybrid_rrf",
            retrieved_clause_ids=["D1"],
            recall_at_5=1.0,
            recall_at_10=1.0,
            precision_at_5=0.2,
            mrr=1.0,
            ndcg_at_5=1.0,
        ),
        QueryMetricScores(
            query_id="Q2",
            category="cat_b",
            method="hybrid_rrf",
            retrieved_clause_ids=["D2"],
            recall_at_5=0.5,
            recall_at_10=1.0,
            precision_at_5=0.2,
            mrr=0.5,
            ndcg_at_5=0.6,
        ),
    ]
    overall = aggregate_metric_scores(sample)
    assert overall.query_count == 2
    assert overall.recall_at_5 == 0.75
    assert overall.mrr == 0.75
    assert set(aggregate_by_category(sample).keys()) == {"cat_a", "cat_b"}
