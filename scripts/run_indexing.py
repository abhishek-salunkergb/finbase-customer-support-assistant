"""CLI script to seed SQLite and build persistent Qdrant + BM25 policy indexes."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import build_service_container  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402


def _stores_already_ready(container) -> tuple[bool, dict[str, int | str]]:
    """Verify existing SQLite, Qdrant, and BM25 stores without loading embedding weights."""
    policy_db = container.policy_db
    qdrant_store = container.qdrant_store
    bm25 = container.bm25_retriever

    if not policy_db.db_path.exists():
        return False, {"reason": "sqlite_missing"}
    sqlite_health = policy_db.get_health_stats()
    canonical = int(sqlite_health["details"].get("canonical_clauses", 0))
    if sqlite_health["status"] != "ok" or canonical <= 0:
        return False, {"reason": "sqlite_empty"}

    if qdrant_store.mode == "local":
        local_path = qdrant_store.local_path
        if local_path is None or not (local_path / "collection").exists():
            return False, {"reason": "qdrant_missing"}
        meta = qdrant_store._read_collection_meta()
        if (
            not meta
            or meta.get("embedding_model") != container.embedding_service.model_name
            or meta.get("embedding_dimension") != container.embedding_service.expected_dimension
        ):
            return False, {"reason": "qdrant_embedding_mismatch"}
    qdrant_health = qdrant_store.health_check()
    qdrant_points = int(qdrant_health.get("points_count", 0))
    if qdrant_health["status"] != "ok" or qdrant_points != canonical:
        return False, {"reason": "qdrant_incomplete", "points": qdrant_points, "canonical": canonical}

    if bm25.index_path is None or not bm25.index_path.exists():
        return False, {"reason": "bm25_missing"}
    bm25_health = bm25.health_check()
    bm25_docs = int(bm25_health.get("documents_count", 0))
    if bm25_health["status"] != "ok" or bm25_docs != canonical:
        return False, {"reason": "bm25_incomplete", "docs": bm25_docs, "canonical": canonical}

    return True, {
        "canonical_clauses": canonical,
        "qdrant_points": qdrant_points,
        "bm25_documents": bm25_docs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed FinBase SQLite store and build Qdrant + BM25 indexes.")
    parser.add_argument("--rebuild", action="store_true", help="Drop and rebuild Qdrant collection before indexing.")
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Skip indexing when consistent SQLite, Qdrant, and BM25 stores already exist.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.LOG_LEVEL, log_format="text")
    container = build_service_container(settings)
    try:
        rebuild = args.rebuild
        if args.if_missing and not rebuild:
            ready, info = _stores_already_ready(container)
            if ready:
                print(json.dumps({"status": "skipped", "consistency_verified": True, **info}, indent=2))
                return 0
            if info.get("reason") == "qdrant_embedding_mismatch":
                rebuild = True
        result = container.knowledge_service.run_indexing(rebuild=rebuild)
        print(result.model_dump_json(indent=2))
        return 0 if result.consistency_verified else 1
    finally:
        container.close()


if __name__ == "__main__":
    raise SystemExit(main())
