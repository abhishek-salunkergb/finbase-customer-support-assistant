"""Standard information-retrieval metrics for evaluating FinBase policy retrieval."""

import math
from statistics import mean
from typing import Iterable

from pydantic import BaseModel, ConfigDict


class QueryMetricScores(BaseModel):
    """Metric values for a single query under one retrieval method."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    category: str
    method: str
    retrieved_clause_ids: list[str]
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_5: float


class MetricAverages(BaseModel):
    """Macro-averaged retrieval metrics across a group of queries."""

    model_config = ConfigDict(frozen=True)

    query_count: int
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_5: float


def _deduplicate_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@k: fraction of relevant items found in the top-k unique results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = set(_deduplicate_preserving_order(retrieved_ids)[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Precision@k: fraction of the k ranked slots occupied by relevant items."""
    if k <= 0:
        return 0.0
    top_k = _deduplicate_preserving_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / k


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (1/rank of first relevant item, optionally capped at k)."""
    if not relevant_ids:
        return 0.0
    ordered = _deduplicate_preserving_order(retrieved_ids)
    window = ordered[:k] if k is not None else ordered
    for rank, cid in enumerate(window, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevance_grades: dict[str, float],
    k: int,
) -> float:
    """Compute normalized Discounted Cumulative Gain (nDCG@k) with exponential gains (2^rel - 1)."""
    if k <= 0 or not relevance_grades:
        return 0.0
    ideal_grades = sorted((g for g in relevance_grades.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0

    idcg = sum(((2.0 ** rel) - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_grades, start=1))
    if idcg <= 0.0:
        return 0.0

    top_k = _deduplicate_preserving_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, cid in enumerate(top_k, start=1):
        rel = relevance_grades.get(cid, 0.0)
        if rel > 0:
            dcg += ((2.0 ** rel) - 1.0) / math.log2(rank + 1)
    return dcg / idcg


def evaluate_single_query(
    *,
    query_id: str,
    category: str,
    method: str,
    retrieved_ids: list[str],
    relevance_grades: dict[str, float],
) -> QueryMetricScores:
    """Compute all standard IR metrics for a single query ranking."""
    relevant_ids = {cid for cid, rel in relevance_grades.items() if rel > 0}
    return QueryMetricScores(
        query_id=query_id,
        category=category,
        method=method,
        retrieved_clause_ids=_deduplicate_preserving_order(retrieved_ids)[:10],
        recall_at_5=round(recall_at_k(retrieved_ids, relevant_ids, 5), 6),
        recall_at_10=round(recall_at_k(retrieved_ids, relevant_ids, 10), 6),
        precision_at_5=round(precision_at_k(retrieved_ids, relevant_ids, 5), 6),
        mrr=round(reciprocal_rank(retrieved_ids, relevant_ids, k=10), 6),
        ndcg_at_5=round(ndcg_at_k(retrieved_ids, relevance_grades, 5), 6),
    )


def aggregate_metric_scores(scores: list[QueryMetricScores]) -> MetricAverages:
    """Compute macro-averaged metrics across a list of evaluated queries."""
    if not scores:
        return MetricAverages(
            query_count=0,
            recall_at_5=0.0,
            recall_at_10=0.0,
            precision_at_5=0.0,
            mrr=0.0,
            ndcg_at_5=0.0,
        )
    return MetricAverages(
        query_count=len(scores),
        recall_at_5=round(mean(s.recall_at_5 for s in scores), 4),
        recall_at_10=round(mean(s.recall_at_10 for s in scores), 4),
        precision_at_5=round(mean(s.precision_at_5 for s in scores), 4),
        mrr=round(mean(s.mrr for s in scores), 4),
        ndcg_at_5=round(mean(s.ndcg_at_5 for s in scores), 4),
    )


def aggregate_by_category(scores: list[QueryMetricScores]) -> dict[str, MetricAverages]:
    """Group query scores by category and compute macro-averages for each category."""
    grouped: dict[str, list[QueryMetricScores]] = {}
    for item in scores:
        grouped.setdefault(item.category, []).append(item)
    return {
        category: aggregate_metric_scores(items)
        for category, items in sorted(grouped.items())
    }
