"""Evaluate FinBase Hybrid RAG retrieval configurations and grounded OpenAI answers.

Computes exact Precision@K, Recall@K, and MRR across Dense (OpenAI + Qdrant),
BM25, and Hybrid RRF at Top-K = 3, 5, and 10, validates policy safety rules
(conflicts, quarantined numerals, missing sections), and evaluates OpenAI
answers for status accuracy, fact coverage, citation validity, and OOS abstention.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import sys
import time
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import build_service_container  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.schemas.chat import ChatRequest  # noqa: E402
from app.schemas.retrieval import RetrievalSearchRequest  # noqa: E402

DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "test_questions.json"
TOP_K_VALUES = (3, 5, 10)
RETRIEVAL_METHODS = ("dense", "bm25", "hybrid")


def _deduplicate_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant clauses present in top-k unique retrieved results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = set(_deduplicate_preserving_order(retrieved_ids)[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k unique slots occupied by relevant clauses."""
    if k <= 0:
        return 0.0
    top_k = _deduplicate_preserving_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / k


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """1 / rank of the first relevant clause within top-k, or 0.0 if absent."""
    if k <= 0 or not relevant_ids:
        return 0.0
    window = _deduplicate_preserving_order(retrieved_ids)[:k]
    for rank, cid in enumerate(window, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def _normalize_text(text: str) -> str:
    cleaned = text.lower().replace("₹", " ")
    # Remove commas inside numbers (e.g. 1,20,000 -> 120000) so formatting differences match fairly.
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    return " ".join(cleaned.split())


def _fact_matches(spec: str, normalized_answer: str) -> bool:
    alternatives = [alt.strip() for alt in spec.split("|") if alt.strip()]
    return any(_normalize_text(alt) in normalized_answer for alt in alternatives)


def _extract_inline_citation_numbers(answer_text: str) -> list[int]:
    return [int(m) for m in re.findall(r"\[(\d+)\]", answer_text)]


def load_questions(path: Path) -> list[dict]:
    """Load grounded evaluation questions from test_questions.json."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("queries") or payload.get("questions") or []
    if not items:
        raise ValueError(f"No evaluation queries found in {path}")
    return list(items)


def evaluate_retrieval_configs(container, settings, questions: list[dict]) -> tuple[dict, dict, dict]:
    """Compare Dense, BM25, and Hybrid RRF across Top-K 3, 5, and 10 plus policy safety."""
    labeled_queries = [q for q in questions if q.get("relevant_clauses")]
    # Structure: metrics_by_method_k[(method, k)] -> list[dict(category, p, r, mrr)]
    metrics_by_method_k: dict[tuple[str, int], list[dict]] = defaultdict(list)

    safety_rows = []
    for item in questions:
        query = item["query"]
        relevant_ids = set(item.get("relevant_clauses", {}).keys())

        if relevant_ids:
            dense_cands = container.hybrid_retriever.search_dense_only(
                query,
                top_k=max(settings.DENSE_TOP_K, 20),
            )
            bm25_cands = container.hybrid_retriever.search_bm25_only(
                query,
                top_k=max(settings.BM25_TOP_K, 20),
            )
            hybrid_out = container.hybrid_retriever.search(
                query,
                top_k=10,
                dense_top_k=max(settings.DENSE_TOP_K, 20),
                bm25_top_k=max(settings.BM25_TOP_K, 20),
                rrf_k=settings.RRF_K,
            )

            ranked_ids = {
                "dense": [c.clause_id for c in dense_cands],
                "bm25": [c.clause_id for c in bm25_cands],
                "hybrid": [c.clause_id for c in hybrid_out.candidates],
            }

            for method in RETRIEVAL_METHODS:
                ids = ranked_ids[method]
                for k in TOP_K_VALUES:
                    metrics_by_method_k[(method, k)].append(
                        {
                            "query_id": item["query_id"],
                            "category": item["category"],
                            "precision": precision_at_k(ids, relevant_ids, k),
                            "recall": recall_at_k(ids, relevant_ids, k),
                            "mrr": reciprocal_rank(ids, relevant_ids, k),
                        }
                    )

        # Evaluate full policy-aware retrieval service at configured default top-k (5)
        resp = container.retrieval_service.search(
            RetrievalSearchRequest(query=query, top_k=5)
        )
        found_conflicts = {
            c.conflict_id for r in resp.results for c in r.conflicts
        }
        expected_conflicts = set(item.get("expected_conflict_ids", []))
        expected_missing = set(item.get("expected_missing_sections", []))
        found_missing = {
            f"{w.document_code}::{w.section_number}"
            for w in resp.metadata.missing_section_warnings
        }
        expects_quarantine = bool(item.get("expects_quarantined_value", False))
        found_quarantine = any(
            fv.is_uncertain and fv.amount is None
            for r in resp.results
            for fv in r.financial_values
        )

        safety_rows.append(
            {
                "query_id": item["query_id"],
                "category": item["category"],
                "conflict_applicable": bool(expected_conflicts),
                "conflict_pass": expected_conflicts <= found_conflicts if expected_conflicts else None,
                "quarantine_applicable": expects_quarantine,
                "quarantine_pass": found_quarantine if expects_quarantine else None,
                "missing_applicable": bool(expected_missing),
                "missing_pass": expected_missing <= found_missing if expected_missing else None,
            }
        )

    macro_table: dict[tuple[str, int], dict[str, float]] = {}
    category_table: dict[tuple[str, int, str], dict[str, float]] = {}
    for method in RETRIEVAL_METHODS:
        for k in TOP_K_VALUES:
            rows = metrics_by_method_k[(method, k)]
            macro_table[(method, k)] = {
                "count": len(rows),
                "precision": round(mean(r["precision"] for r in rows), 4) if rows else 0.0,
                "recall": round(mean(r["recall"] for r in rows), 4) if rows else 0.0,
                "mrr": round(mean(r["mrr"] for r in rows), 4) if rows else 0.0,
            }
            by_cat: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_cat[r["category"]].append(r)
            for cat, cat_rows in sorted(by_cat.items()):
                category_table[(method, k, cat)] = {
                    "count": len(cat_rows),
                    "precision": round(mean(r["precision"] for r in cat_rows), 4),
                    "recall": round(mean(r["recall"] for r in cat_rows), 4),
                    "mrr": round(mean(r["mrr"] for r in cat_rows), 4),
                }

    conflict_checks = [r for r in safety_rows if r["conflict_applicable"]]
    quarantine_checks = [r for r in safety_rows if r["quarantine_applicable"]]
    missing_checks = [r for r in safety_rows if r["missing_applicable"]]

    safety_summary = {
        "total_labeled_retrieval_queries": len(labeled_queries),
        "conflict_passed": sum(1 for r in conflict_checks if r["conflict_pass"]),
        "conflict_total": len(conflict_checks),
        "quarantine_passed": sum(1 for r in quarantine_checks if r["quarantine_pass"]),
        "quarantine_total": len(quarantine_checks),
        "missing_passed": sum(1 for r in missing_checks if r["missing_pass"]),
        "missing_total": len(missing_checks),
    }
    return macro_table, category_table, safety_summary


def evaluate_answer_item(container, item: dict, top_k: int) -> dict:
    """Run live AnswerService.generate_answer() and verify status, facts, citations & safety."""
    query = item["query"]
    # Also fetch expanded retrieval provenance from AnswerService._retrieve_context cleanly via generate_answer
    response = container.answer_service.generate_answer(
        ChatRequest(question=query, top_k=top_k)
    )
    # Retrieve context at top_k plus check provenance against full retrieval pool (top_k + expansions)
    base_retrieval = container.retrieval_service.search(
        RetrievalSearchRequest(query=query, top_k=max(top_k, 10))
    )
    candidate_clause_ids = {r.clause_id for r in base_retrieval.results}
    # AnswerService may also expand sibling clauses within primary documents
    primary_docs = {r.document_code for r in base_retrieval.results[:3]}
    citation_clause_ids = [c.clause_id for c in response.citations]
    citation_doc_codes = {c.document_code for c in response.citations}

    expected_status = item.get("expected_status", "answered")
    status_match = response.status == expected_status

    expected_facts = list(item.get("expected_facts", []))
    norm_answer = _normalize_text(response.answer)
    matched_facts = [f for f in expected_facts if _fact_matches(f, norm_answer)]
    fact_coverage = (len(matched_facts) / len(expected_facts)) if expected_facts else 1.0

    inline_nums = _extract_inline_citation_numbers(response.answer)
    if expected_status == "insufficient_evidence":
        citation_numbering_ok = len(inline_nums) == 0 and len(response.citations) == 0
    else:
        citation_numbering_ok = all(1 <= n <= len(response.citations) for n in inline_nums)

    # Every citation clause_id must map to an actual document clause returned by retrieval/expansion
    db_clauses = container.policy_db.get_clauses_by_ids(citation_clause_ids)
    provenance_ok = (len(db_clauses) == len(set(citation_clause_ids))) and (
        all(
            (cid in candidate_clause_ids or db_clauses[cid].document.document_code in primary_docs)
            for cid in citation_clause_ids
        )
        if citation_clause_ids
        else True
    )

    expected_docs = set(item.get("expected_document_codes", []))
    if not expected_docs:
        doc_code_ok = len(response.citations) == 0
    else:
        doc_code_ok = bool(citation_doc_codes & expected_docs) and (
            citation_doc_codes <= expected_docs if len(expected_docs) == 1 else True
        )

    is_oos = item.get("category") == "out_of_scope"
    oos_ok = (
        response.status == "insufficient_evidence"
        and len(response.citations) == 0
        and len(response.conflicts) == 0
        and len(response.warnings) == 0
    ) if is_oos else None

    expected_conflicts = set(item.get("expected_conflict_ids", []))
    found_conflicts = {c.conflict_id for c in response.conflicts}
    conflict_disclosure_ok = (
        expected_conflicts <= found_conflicts and response.status == "policy_conflict"
    ) if expected_conflicts else None

    expects_quarantine = bool(item.get("expects_quarantined_value", False))
    if expects_quarantine:
        quarantine_disclosure_ok = (
            response.status == "uncertain_information"
            and len(response.warnings) > 0
            and any(w in norm_answer for w in ("uncertain", "corrupt", "cannot", "unreliable", "incomplete"))
        )
    else:
        quarantine_disclosure_ok = None

    return {
        "query_id": item["query_id"],
        "category": item["category"],
        "expected_status": expected_status,
        "actual_status": response.status,
        "status_match": status_match,
        "matched_facts": len(matched_facts),
        "total_facts": len(expected_facts),
        "fact_coverage": round(fact_coverage, 4),
        "missing_facts": [f for f in expected_facts if f not in matched_facts],
        "citation_count": len(response.citations),
        "citation_numbering_ok": citation_numbering_ok,
        "provenance_ok": provenance_ok,
        "doc_code_ok": doc_code_ok,
        "oos_ok": oos_ok,
        "conflict_disclosure_ok": conflict_disclosure_ok,
        "quarantine_disclosure_ok": quarantine_disclosure_ok,
    }


def _print_retrieval_report(macro_table: dict, category_table: dict, safety_summary: dict) -> None:
    print("\n=== RETRIEVAL CONFIGURATION COMPARISON (Dense vs BM25 vs Hybrid RRF @ Top-K 3, 5, 10) ===")
    print(f"Evaluated on {safety_summary['total_labeled_retrieval_queries']} labeled queries across all 6 PDFs")
    print(f"{'Method':<10} {'Top-K':>5} {'Precision@K':>12} {'Recall@K':>10} {'MRR@K':>10}")
    print("-" * 52)
    for k in TOP_K_VALUES:
        for method in RETRIEVAL_METHODS:
            m = macro_table[(method, k)]
            print(
                f"{method.upper():<10} {k:>5} {m['precision']:>12.4f} {m['recall']:>10.4f} {m['mrr']:>10.4f}"
            )
        print("-" * 52)

    categories = sorted({cat for (_, _, cat) in category_table.keys()})
    print("\n=== CATEGORY-LEVEL RETRIEVAL BREAKDOWN (Hybrid RRF @ Top-K = 5 vs 10) ===")
    print(f"{'Category':<22} {'N':>3} {'P@5':>8} {'R@5':>8} {'MRR@5':>8} {'P@10':>8} {'R@10':>8} {'MRR@10':>8}")
    print("-" * 79)
    for cat in categories:
        k5 = category_table[("hybrid", 5, cat)]
        k10 = category_table[("hybrid", 10, cat)]
        print(
            f"{cat:<22} {k5['count']:>3} "
            f"{k5['precision']:>8.4f} {k5['recall']:>8.4f} {k5['mrr']:>8.4f} "
            f"{k10['precision']:>8.4f} {k10['recall']:>8.4f} {k10['mrr']:>8.4f}"
        )

    print("\n=== POLICY SAFETY VALIDATION (Retrieval + Deterministic Validator @ Top-K = 5) ===")
    print(
        f"- Conflict Surfacing Rate:       {safety_summary['conflict_passed']}/{safety_summary['conflict_total']}"
    )
    print(
        f"- Quarantined Value Flag Rate:   {safety_summary['quarantine_passed']}/{safety_summary['quarantine_total']}"
    )
    print(
        f"- Missing Section Warning Rate:  {safety_summary['missing_passed']}/{safety_summary['missing_total']}"
    )
    print(
        "\nNote on chunk_size / overlap: Production ingestion uses structure-aware clause extraction "
        "(sections, table rows, FAQ items) keyed by canonical clause_id; sliding-window fixed chunks lack "
        "canonical clause_id mappings for direct clause-level Precision@K/Recall@K/MRR comparison."
    )


def _print_answer_summary(answer_rows: list[dict], errors: list[tuple[str, str]]) -> None:
    print("\n=== DETERMINISTIC RAG ANSWER EVALUATION (Live OpenAI) ===")
    print(f"Evaluated queries: {len(answer_rows)} | Errors: {len(errors)}")
    if errors:
        for qid, msg in errors:
            print(f"  ! ERROR {qid}: {msg}")
    if not answer_rows:
        return

    status_acc = mean(1.0 if r["status_match"] else 0.0 for r in answer_rows)
    fact_cov = mean(r["fact_coverage"] for r in answer_rows)
    cit_num_acc = mean(1.0 if r["citation_numbering_ok"] else 0.0 for r in answer_rows)
    prov_acc = mean(1.0 if r["provenance_ok"] else 0.0 for r in answer_rows)
    doc_acc = mean(1.0 if r["doc_code_ok"] else 0.0 for r in answer_rows)

    oos_rows = [r for r in answer_rows if r["oos_ok"] is not None]
    conf_rows = [r for r in answer_rows if r["conflict_disclosure_ok"] is not None]
    quar_rows = [r for r in answer_rows if r["quarantine_disclosure_ok"] is not None]

    print(f"- Expected Status Match:       {sum(r['status_match'] for r in answer_rows)}/{len(answer_rows)} ({status_acc:.4f})")
    print(f"- Mean Expected Fact Coverage: {fact_cov:.4f}")
    print(f"- Citation Numbering Valid:    {sum(r['citation_numbering_ok'] for r in answer_rows)}/{len(answer_rows)} ({cit_num_acc:.4f})")
    print(f"- Citation Clause Provenance:  {sum(r['provenance_ok'] for r in answer_rows)}/{len(answer_rows)} ({prov_acc:.4f})")
    print(f"- Expected Document-Code OK:   {sum(r['doc_code_ok'] for r in answer_rows)}/{len(answer_rows)} ({doc_acc:.4f})")
    if oos_rows:
        print(f"- Out-of-Scope Abstention:     {sum(1 for r in oos_rows if r['oos_ok'])}/{len(oos_rows)}")
    if conf_rows:
        print(f"- Conflict Disclosure Checks:  {sum(1 for r in conf_rows if r['conflict_disclosure_ok'])}/{len(conf_rows)}")
    if quar_rows:
        print(f"- Quarantine Disclosure Checks:{sum(1 for r in quar_rows if r['quarantine_disclosure_ok'])}/{len(quar_rows)}")

    print("\nPer-query answer checks:")
    for r in answer_rows:
        flags = []
        if not r["status_match"]:
            flags.append(f"status={r['actual_status']}!=exp:{r['expected_status']}")
        if r["missing_facts"]:
            flags.append(f"missed={r['missing_facts']}")
        if not r["citation_numbering_ok"]:
            flags.append("bad_cit_num")
        if not r["provenance_ok"]:
            flags.append("bad_prov")
        if not r["doc_code_ok"]:
            flags.append("bad_doc")
        note = "OK" if not flags else "; ".join(flags)
        print(
            f"  {r['query_id']} [{r['category']}] status={r['actual_status']} "
            f"facts={r['matched_facts']}/{r['total_facts']} cits={r['citation_count']} -> {note}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate FinBase retrieval configurations and OpenAI RAG answers."
    )
    parser.add_argument("--questions-file", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--top-k", type=int, default=5, help="Top-k for live answer evaluation.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only Dense/BM25/Hybrid Top-K comparison and safety checks (no OpenAI calls).",
    )
    parser.add_argument(
        "--answer-limit",
        type=int,
        default=None,
        help="Optional cap on number of questions to evaluate against live OpenAI.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.2,
        help="Seconds to pause between live OpenAI API calls.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level="WARNING", log_format="text")
    questions = load_questions(args.questions_file)

    container = build_service_container(settings)
    try:
        macro_table, category_table, safety_summary = evaluate_retrieval_configs(
            container, settings, questions
        )
        _print_retrieval_report(macro_table, category_table, safety_summary)

        if args.retrieval_only:
            return 0
        if not settings.has_openai_api_key:
            print("\nOpenAI answer evaluation skipped: OPENAI_API_KEY not configured in .env.")
            return 0

        answer_questions = questions[: args.answer_limit] if args.answer_limit is not None else questions
        answer_rows = []
        errors: list[tuple[str, str]] = []
        for idx, item in enumerate(answer_questions):
            if idx > 0 and args.request_delay > 0 and item.get("category") != "out_of_scope":
                time.sleep(args.request_delay)
            try:
                answer_rows.append(evaluate_answer_item(container, item, top_k=args.top_k))
            except Exception as first_exc:
                # One clean backoff retry in case OpenAI rate limits briefly throttled the request.
                if "ExternalServiceError" in type(first_exc).__name__:
                    time.sleep(20.0)
                    try:
                        answer_rows.append(evaluate_answer_item(container, item, top_k=args.top_k))
                        continue
                    except Exception as retry_exc:
                        errors.append((item["query_id"], f"{type(retry_exc).__name__}: {retry_exc}"))
                        continue
                errors.append((item["query_id"], f"{type(first_exc).__name__}: {first_exc}"))

        _print_answer_summary(answer_rows, errors)
        return 1 if errors else 0
    finally:
        container.close()


if __name__ == "__main__":
    raise SystemExit(main())
