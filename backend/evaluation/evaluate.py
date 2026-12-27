"""Run end-to-end RAG evaluation questions against the live FinBase application pipeline."""

import argparse
import json
from pathlib import Path
import sys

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


def load_questions(path: Path) -> list[dict[str, str]]:
    """Load evaluation questions from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("questions", []))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate FinBase hybrid retrieval and grounded Gemini answers."
    )
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to test_questions.json.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k clauses to retrieve.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of questions to run.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run hybrid retrieval and policy validation without calling Gemini.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level="WARNING", log_format="text")

    questions = load_questions(args.questions_file)
    if args.limit is not None:
        questions = questions[: args.limit]

    run_llm = (not args.retrieval_only) and settings.has_gemini_api_key
    container = build_service_container(settings)

    try:
        print(f"Loaded {len(questions)} questions from {args.questions_file}")
        print(
            f"Mode: {'Retrieval + Gemini' if run_llm else 'Retrieval Only'} "
            f"(top_k={args.top_k}, gemini_key_configured={settings.has_gemini_api_key})"
        )
        print("=" * 80)

        for item in questions:
            qid = item.get("id", "?")
            category = item.get("category", "general")
            question = item["question"]

            retrieval = container.retrieval_service.search(
                RetrievalSearchRequest(query=question, top_k=args.top_k)
            )
            conflicts = {
                c.conflict_id: c
                for r in retrieval.results
                for c in r.conflicts
            }
            missing_warnings = retrieval.metadata.missing_section_warnings
            uncertain_items = [r for r in retrieval.results if r.is_uncertain]

            print(f"[{qid}] ({category}) {question}")
            print(
                f"  Retrieved clauses: {len(retrieval.results)} | "
                f"Conflicts: {len(conflicts)} | "
                f"Uncertain clauses: {len(uncertain_items)} | "
                f"Missing-section warnings: {len(missing_warnings)}"
            )
            for idx, r in enumerate(retrieval.results, start=1):
                methods = ",".join(r.retrieval_methods)
                print(
                    f"    #{idx} {r.clause_id} [{r.document_code} Sec {r.section_number} p.{r.page_number}] "
                    f"(rrf={r.rrf_score:.4f}, via={methods})"
                )

            for conflict in conflicts.values():
                print(f"    ! CONFLICT {conflict.conflict_id}: {conflict.conflict_description}")
            for warning in missing_warnings:
                print(f"    ! MISSING SECTION: {warning.document_code} Sec {warning.section_number} - {warning.reason}")

            if run_llm:
                try:
                    response = container.answer_service.generate_answer(
                        ChatRequest(question=question, top_k=args.top_k)
                    )
                    preview = " ".join(response.answer.split())
                    if len(preview) > 280:
                        preview = preview[:277] + "..."
                    print(f"  Answer status: {response.status}")
                    print(f"  Answer: {preview}")
                    print(f"  Citations returned: {len(response.citations)}")
                    for cit in response.citations:
                        print(
                            f"    [Cit #{cit.citation_number}] {cit.document_code} | "
                            f"Sec {cit.section_number} | p.{cit.page_number} | {cit.clause_id}"
                        )
                except Exception as exc:
                    print(f"  Gemini call error: {type(exc).__name__}: {exc}")
            elif not args.retrieval_only and not settings.has_gemini_api_key:
                print("  Gemini answer skipped: GOOGLE_API_KEY / GEMINI_API_KEY not set in .env.")

            print("-" * 80)

        return 0
    finally:
        container.close()


if __name__ == "__main__":
    raise SystemExit(main())
