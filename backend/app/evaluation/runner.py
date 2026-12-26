"""Deterministic retrieval evaluation runner comparing Dense, BM25, and Hybrid RRF."""

from datetime import datetime, timezone
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..core.config import Settings
from ..core.exceptions import ConfigurationError
from ..core.logging import get_logger
from ..rag.hybrid import HybridRetriever
from ..schemas.retrieval import RetrievalSearchRequest
from ..services.retrieval_service import RetrievalService
from .metrics import (
    MetricAverages,
    QueryMetricScores,
    aggregate_by_category,
    aggregate_metric_scores,
    evaluate_single_query,
)

logger = get_logger(__name__)


class EvalQueryItem(BaseModel):
    """Single labeled evaluation query entry."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    category: str
    query: str
    relevant_clauses: dict[str, float]
    expected_document_codes: list[str] = Field(default_factory=list)
    expected_conflict_ids: list[str] = Field(default_factory=list)
    expects_uncertainty: bool = False
    expects_quarantined_value: bool = False
    expected_missing_sections: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    """Full labeled retrieval evaluation dataset."""

    model_config = ConfigDict(frozen=True)

    dataset_name: str
    version: str
    description: str
    queries: list[EvalQueryItem]


class PolicySafetyEvalItem(BaseModel):
    """End-to-end policy-aware validation check result for one evaluation query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    category: str
    conflicts_expected: list[str]
    conflicts_found: list[str]
    conflict_pass: bool | None
    uncertainty_expected: bool
    uncertainty_found: bool
    uncertainty_pass: bool | None
    missing_sections_expected: list[str]
    missing_sections_found: list[str]
    missing_section_pass: bool | None


class MethodEvaluationReport(BaseModel):
    """Complete evaluation summary for a single retrieval method."""

    model_config = ConfigDict(frozen=True)

    method: str
    overall: MetricAverages
    by_category: dict[str, MetricAverages]
    per_query: list[QueryMetricScores]


class PolicySafetySummary(BaseModel):
    """Aggregate policy-aware safety metrics across applicable evaluation queries and unique issues."""

    model_config = ConfigDict(frozen=True)

    unique_conflicts_total: int
    unique_conflicts_passed: int
    unique_conflict_surfacing_rate: float
    conflict_queries_total: int
    conflict_queries_passed: int
    conflict_surfacing_rate: float
    quarantined_value_queries_total: int
    quarantined_value_queries_passed: int
    quarantined_value_flag_rate: float
    uncertainty_queries_total: int
    uncertainty_queries_passed: int
    uncertainty_flag_rate: float
    missing_section_queries_total: int
    missing_section_queries_passed: int
    missing_section_warning_rate: float
    per_query: list[PolicySafetyEvalItem]


class RetrievalEvaluationArtifact(BaseModel):
    """Full machine-readable evaluation artifact saved to data/evaluation/."""

    model_config = ConfigDict(frozen=True)

    dataset_name: str
    dataset_version: str
    total_queries: int
    generated_at: str
    embedding_model: str
    rrf_k: int
    dense_top_k: int
    bm25_top_k: int
    eval_top_k: int
    reranking_enabled: bool
    methods: dict[str, MethodEvaluationReport]
    policy_safety: PolicySafetySummary


def load_eval_dataset(path: Path) -> EvalDataset:
    """Load and validate the labeled evaluation dataset from JSON."""
    if not path.exists():
        raise ConfigurationError(f"Evaluation dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total > 0 else 0.0


def evaluate_retrieval_pipeline(
    *,
    settings: Settings,
    hybrid_retriever: HybridRetriever,
    retrieval_service: RetrievalService,
    dataset_path: Path | None = None,
    output_json_path: Path | None = None,
    output_report_path: Path | None = None,
    eval_top_k: int = 10,
) -> RetrievalEvaluationArtifact:
    """Run Dense, BM25, Hybrid RRF, and Policy Safety evaluations deterministically."""
    resolved_dataset = dataset_path or settings.resolve_path("data/evaluation/retrieval_eval_dataset.json")
    resolved_json = output_json_path or settings.resolve_path("data/evaluation/retrieval_eval_results.json")
    resolved_report = output_report_path or settings.resolve_path("docs/retrieval_evaluation_report.md")

    dataset = load_eval_dataset(resolved_dataset)
    logger.info(
        "Starting retrieval evaluation",
        extra={"dataset": dataset.dataset_name, "queries": len(dataset.queries)},
    )

    per_method_scores: dict[str, list[QueryMetricScores]] = {
        "dense": [],
        "bm25": [],
        "hybrid_rrf": [],
    }
    safety_items: list[PolicySafetyEvalItem] = []

    for item in dataset.queries:
        dense_cands = hybrid_retriever.search_dense_only(item.query, top_k=eval_top_k)
        bm25_cands = hybrid_retriever.search_bm25_only(item.query, top_k=eval_top_k)
        hybrid_out = hybrid_retriever.search(
            item.query,
            top_k=eval_top_k,
            dense_top_k=settings.DENSE_TOP_K,
            bm25_top_k=settings.BM25_TOP_K,
            rrf_k=settings.RRF_K,
        )

        per_method_scores["dense"].append(
            evaluate_single_query(
                query_id=item.query_id,
                category=item.category,
                method="dense",
                retrieved_ids=[c.clause_id for c in dense_cands],
                relevance_grades=item.relevant_clauses,
            )
        )
        per_method_scores["bm25"].append(
            evaluate_single_query(
                query_id=item.query_id,
                category=item.category,
                method="bm25",
                retrieved_ids=[c.clause_id for c in bm25_cands],
                relevance_grades=item.relevant_clauses,
            )
        )
        per_method_scores["hybrid_rrf"].append(
            evaluate_single_query(
                query_id=item.query_id,
                category=item.category,
                method="hybrid_rrf",
                retrieved_ids=[c.clause_id for c in hybrid_out.candidates],
                relevance_grades=item.relevant_clauses,
            )
        )

        validated = retrieval_service.search(
            RetrievalSearchRequest(
                query=item.query,
                top_k=eval_top_k,
                dense_top_k=settings.DENSE_TOP_K,
                bm25_top_k=settings.BM25_TOP_K,
            )
        )
        found_conflicts = sorted({cid for res in validated.results for cid in res.conflict_ids})
        conflict_pass: bool | None = None
        if item.expected_conflict_ids:
            conflict_pass = all(c in found_conflicts for c in item.expected_conflict_ids)

        uncertainty_found = validated.metadata.has_any_uncertainty
        has_quarantined_numeral = any(
            fv.is_uncertain and fv.amount is None
            for res in validated.results
            for fv in res.financial_values
        )
        uncertainty_pass: bool | None = (
            (uncertainty_found if not item.expects_quarantined_value else has_quarantined_numeral)
            if item.expects_uncertainty
            else None
        )

        found_missing = sorted(
            f"{w.document_code}::{w.section_number}"
            for w in validated.metadata.missing_section_warnings
        )
        missing_pass: bool | None = None
        if item.expected_missing_sections:
            missing_pass = all(m in found_missing for m in item.expected_missing_sections)

        safety_items.append(
            PolicySafetyEvalItem(
                query_id=item.query_id,
                category=item.category,
                conflicts_expected=item.expected_conflict_ids,
                conflicts_found=found_conflicts,
                conflict_pass=conflict_pass,
                uncertainty_expected=item.expects_uncertainty,
                uncertainty_found=uncertainty_found,
                uncertainty_pass=uncertainty_pass,
                missing_sections_expected=item.expected_missing_sections,
                missing_sections_found=found_missing,
                missing_section_pass=missing_pass,
            )
        )

    methods_report = {
        method_name: MethodEvaluationReport(
            method=method_name,
            overall=aggregate_metric_scores(scores),
            by_category=aggregate_by_category(scores),
            per_query=scores,
        )
        for method_name, scores in per_method_scores.items()
    }

    conflict_applicable = [s for s in safety_items if s.conflict_pass is not None]
    expected_unique_conflicts = {
        cid for item in dataset.queries for cid in item.expected_conflict_ids
    }
    passed_unique_conflicts = {
        cid
        for item, safety in zip(dataset.queries, safety_items, strict=True)
        for cid in item.expected_conflict_ids
        if cid in safety.conflicts_found
    }

    uncertainty_applicable = [s for s in safety_items if s.uncertainty_pass is not None]
    quarantined_applicable = [
        safety
        for item, safety in zip(dataset.queries, safety_items, strict=True)
        if item.expects_quarantined_value
    ]
    missing_applicable = [s for s in safety_items if s.missing_section_pass is not None]

    policy_safety = PolicySafetySummary(
        unique_conflicts_total=len(expected_unique_conflicts),
        unique_conflicts_passed=len(passed_unique_conflicts),
        unique_conflict_surfacing_rate=_rate(
            len(passed_unique_conflicts), len(expected_unique_conflicts)
        ),
        conflict_queries_total=len(conflict_applicable),
        conflict_queries_passed=sum(1 for s in conflict_applicable if s.conflict_pass),
        conflict_surfacing_rate=_rate(
            sum(1 for s in conflict_applicable if s.conflict_pass), len(conflict_applicable)
        ),
        quarantined_value_queries_total=len(quarantined_applicable),
        quarantined_value_queries_passed=sum(1 for s in quarantined_applicable if s.uncertainty_pass),
        quarantined_value_flag_rate=_rate(
            sum(1 for s in quarantined_applicable if s.uncertainty_pass),
            len(quarantined_applicable),
        ),
        uncertainty_queries_total=len(uncertainty_applicable),
        uncertainty_queries_passed=sum(1 for s in uncertainty_applicable if s.uncertainty_pass),
        uncertainty_flag_rate=_rate(
            sum(1 for s in uncertainty_applicable if s.uncertainty_pass),
            len(uncertainty_applicable),
        ),
        missing_section_queries_total=len(missing_applicable),
        missing_section_queries_passed=sum(1 for s in missing_applicable if s.missing_section_pass),
        missing_section_warning_rate=_rate(
            sum(1 for s in missing_applicable if s.missing_section_pass),
            len(missing_applicable),
        ),
        per_query=safety_items,
    )

    artifact = RetrievalEvaluationArtifact(
        dataset_name=dataset.dataset_name,
        dataset_version=dataset.version,
        total_queries=len(dataset.queries),
        generated_at=datetime.now(timezone.utc).isoformat(),
        embedding_model=settings.EMBEDDING_MODEL,
        rrf_k=settings.RRF_K,
        dense_top_k=settings.DENSE_TOP_K,
        bm25_top_k=settings.BM25_TOP_K,
        eval_top_k=eval_top_k,
        reranking_enabled=settings.RERANKING_ENABLED,
        methods=methods_report,
        policy_safety=policy_safety,
    )

    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    resolved_json.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")

    markdown = render_evaluation_report_markdown(artifact, dataset)
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(markdown, encoding="utf-8")

    logger.info(
        "Completed retrieval evaluation",
        extra={
            "dense_mrr": methods_report["dense"].overall.mrr,
            "bm25_mrr": methods_report["bm25"].overall.mrr,
            "hybrid_mrr": methods_report["hybrid_rrf"].overall.mrr,
        },
    )
    return artifact


def render_evaluation_report_markdown(
    artifact: RetrievalEvaluationArtifact,
    dataset: EvalDataset,
) -> str:
    """Render an evidence-based Markdown report strictly from measured evaluation outputs."""
    query_map: dict[str, EvalQueryItem] = {q.query_id: q for q in dataset.queries}
    dense = artifact.methods["dense"]
    bm25 = artifact.methods["bm25"]
    hybrid = artifact.methods["hybrid_rrf"]

    cat_counts: dict[str, int] = {}
    for q in dataset.queries:
        cat_counts[q.category] = cat_counts.get(q.category, 0) + 1

    lines: list[str] = [
        "# FinBase Phase 3 — Retrieval Evaluation Report",
        "",
        f"**Dataset:** `{artifact.dataset_name}` (`v{artifact.dataset_version}`, {artifact.total_queries} queries)",
        f"**Generated (UTC):** `{artifact.generated_at}`",
        f"**Embedding Model:** `{artifact.embedding_model}`",
        f"**Fusion Parameters:** `rrf_k={artifact.rrf_k}`, `dense_top_k={artifact.dense_top_k}`, `bm25_top_k={artifact.bm25_top_k}`, `eval_top_k={artifact.eval_top_k}`",
        f"**Reranking Enabled:** `{artifact.reranking_enabled}`",
        "",
        "## 1. Dataset Methodology",
        "",
        "All queries in `data/evaluation/retrieval_eval_dataset.json` are mapped directly to verified canonical `clause_id` records in `data/structured/finbase_policies.db` and verified missing TOC sections from Phase 2.1. Graded relevance labels are used for `nDCG@5` (`2` = primary policy rule/table/SLA row directly answering the query; `1` = directly supporting FAQ or corroborating clause).",
        "",
        "| Category | Query Count | Focus |",
        "|---|---:|---|",
    ]
    cat_descriptions = {
        "exact_keyword": "Exact NPCI codes, policy rule codes, ratios, and statutory form terms",
        "natural_language": "Standard customer support questions phrased naturally",
        "paraphrased": "Colloquial wording testing semantic matching beyond exact tokens",
        "numerical_financial": "Slabs, fees, APRs, caps, GST, and tiered thresholds",
        "conditional_policy": "Time windows, tier conditions, metro vs non-metro rules, and prerequisites",
        "policy_conflict": "All 6 Phase 2.1 unresolved policy contradictions",
        "quarantined_value": "Corrupted source numerals (`I5,00,0`, `I1,00,0`) flagged as uncertain",
        "missing_section": "Queries targeting TOC-listed sections absent from source PDFs",
        "cross_document": "Queries spanning 2-3 FinBase policy documents simultaneously",
    }
    for cat, count in sorted(cat_counts.items()):
        lines.append(f"| `{cat}` | {count} | {cat_descriptions.get(cat, '')} |")

    lines.extend(
        [
            "",
            "## 2. Evaluation Metric Definitions",
            "",
            "- **Recall@5 / Recall@10:** Fraction of a query's labeled relevant clauses present in the top-5 / top-10 unique retrieved results.",
            "- **Precision@5:** Fraction of the 5 top-ranked slots occupied by relevant clauses (`hits_in_top_5 / 5`). Note: queries with fewer than 5 labeled relevant clauses have a theoretical Precision@5 ceiling below 1.0 (e.g., 1 relevant clause caps Precision@5 at 0.2000).",
            "- **MRR (Mean Reciprocal Rank):** Mean across queries of `1 / rank` of the first relevant clause found within the top 10 (`0.0` if none in top 10).",
            "- **nDCG@5:** Normalized Discounted Cumulative Gain at rank 5 using exponential gains `(2^rel - 1) / log2(rank + 1)` over graded relevance labels (`2` vs `1`).",
            "",
            "## 3. Overall Comparison: Dense vs BM25 vs Hybrid RRF",
            "",
            "| Method | Queries | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Dense (`{artifact.embedding_model}`) | {dense.overall.query_count} | {dense.overall.recall_at_5:.4f} | {dense.overall.recall_at_10:.4f} | {dense.overall.precision_at_5:.4f} | {dense.overall.mrr:.4f} | {dense.overall.ndcg_at_5:.4f} |",
            f"| BM25 (financial tokenizer) | {bm25.overall.query_count} | {bm25.overall.recall_at_5:.4f} | {bm25.overall.recall_at_10:.4f} | {bm25.overall.precision_at_5:.4f} | {bm25.overall.mrr:.4f} | {bm25.overall.ndcg_at_5:.4f} |",
            f"| Hybrid RRF (`k={artifact.rrf_k}`) | {hybrid.overall.query_count} | {hybrid.overall.recall_at_5:.4f} | {hybrid.overall.recall_at_10:.4f} | {hybrid.overall.precision_at_5:.4f} | {hybrid.overall.mrr:.4f} | {hybrid.overall.ndcg_at_5:.4f} |",
            "",
            "## 4. Category-Level Results",
            "",
            "| Category | n | Dense R@5 | BM25 R@5 | Hybrid R@5 | Dense R@10 | BM25 R@10 | Hybrid R@10 | Dense MRR | BM25 MRR | Hybrid MRR | Hybrid nDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cat in sorted(hybrid.by_category.keys()):
        d_m = dense.by_category[cat]
        b_m = bm25.by_category[cat]
        h_m = hybrid.by_category[cat]
        lines.append(
            f"| `{cat}` | {h_m.query_count} | {d_m.recall_at_5:.4f} | {b_m.recall_at_5:.4f} | {h_m.recall_at_5:.4f} | "
            f"{d_m.recall_at_10:.4f} | {b_m.recall_at_10:.4f} | {h_m.recall_at_10:.4f} | "
            f"{d_m.mrr:.4f} | {b_m.mrr:.4f} | {h_m.mrr:.4f} | {h_m.ndcg_at_5:.4f} |"
        )

    ps = artifact.policy_safety
    lines.extend(
        [
            "",
            "## 5. Policy-Aware Safety Validation (Validated Hybrid Pipeline)",
            "",
            "| Safety Check | Passed / Total | Denominator Meaning | Rate |",
            "|---|---:|---|---:|",
            f"| Unique Unresolved Conflicts Surfaced | {ps.unique_conflicts_passed} / {ps.unique_conflicts_total} | 6 unique unresolved conflicts in SQLite | {ps.unique_conflict_surfacing_rate:.4f} |",
            f"| Conflict-Applicable Query Checks | {ps.conflict_queries_passed} / {ps.conflict_queries_total} | 6 `policy_conflict` queries + `EVAL-009` (`CONF-PAY-SLA-001`) | {ps.conflict_surfacing_rate:.4f} |",
            f"| Quarantined Financial Value Queries | {ps.quarantined_value_queries_passed} / {ps.quarantined_value_queries_total} | 4 queries touching 2 unique corrupted numerals (`I5,00,0`, `I1,00,0`) | {ps.quarantined_value_flag_rate:.4f} |",
            f"| All Uncertainty-Labeled Queries | {ps.uncertainty_queries_passed} / {ps.uncertainty_queries_total} | 4 corrupted-numeral queries + 2 uncertain-table queries (`EVAL-006`, `EVAL-036`) | {ps.uncertainty_flag_rate:.4f} |",
            f"| Missing TOC Section Warnings Emitted | {ps.missing_section_queries_passed} / {ps.missing_section_queries_total} | 4 `missing_section` queries + `EVAL-031` (`KYC::21`) | {ps.missing_section_warning_rate:.4f} |",
            "",
            "## 6. Failure and Partial-Recall Cases (Hybrid RRF)",
            "",
        ]
    )

    imperfect = [
        q for q in hybrid.per_query if q.recall_at_10 < 1.0 or q.mrr < 0.5
    ]
    if not imperfect:
        lines.append("All queries achieved `Recall@10 = 1.0` and `MRR >= 0.5` under Hybrid RRF.")
    else:
        lines.extend(
            [
                "Queries where Hybrid RRF had `Recall@10 < 1.0` or `MRR < 0.5`:",
                "",
                "| Query ID | Category | R@5 | R@10 | MRR | Query Text |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for q in imperfect:
            q_text = query_map[q.query_id].query.replace("|", "\\|")
            lines.append(
                f"| `{q.query_id}` | `{q.category}` | {q.recall_at_5:.4f} | {q.recall_at_10:.4f} | {q.mrr:.4f} | {q_text} |"
            )

    lines.extend(
        [
            "",
            "## 7. Honest Interpretation",
            "",
            f"- **Overall ranking comparison:** Hybrid RRF achieved `Recall@5={hybrid.overall.recall_at_5:.4f}`, `Recall@10={hybrid.overall.recall_at_10:.4f}`, `MRR={hybrid.overall.mrr:.4f}`, and `nDCG@5={hybrid.overall.ndcg_at_5:.4f}`, compared with Dense (`R@5={dense.overall.recall_at_5:.4f}`, `R@10={dense.overall.recall_at_10:.4f}`, `MRR={dense.overall.mrr:.4f}`, `nDCG@5={dense.overall.ndcg_at_5:.4f}`) and BM25 (`R@5={bm25.overall.recall_at_5:.4f}`, `R@10={bm25.overall.recall_at_10:.4f}`, `MRR={bm25.overall.mrr:.4f}`, `nDCG@5={bm25.overall.ndcg_at_5:.4f}`).",
            "- **Where differences occur:** Exact policy/error identifiers (e.g., `U69`, `SAV-OPS-401`, `CC-SEC-404`, `FOIR`) benefit from BM25 token preservation, whereas paraphrased and natural-language queries benefit from semantic matching in `BAAI/bge-small-en-v1.5`. Repeated boilerplate/near-duplicate operational FAQ entries (`case 1..100` differing only by case index) compete for top-5 slots in some categories, reducing `Precision@5` and `Recall@5` when multiple distinct clauses are labeled.",
            "- **Safety guarantees:** Conflict surfacing, quarantined value uncertainty flagging, and missing TOC section warnings operate deterministically on top of retrieved evidence via SQLite metadata without altering raw rankings or guessing missing values.",
        ]
    )
    return "\n".join(lines) + "\n"
