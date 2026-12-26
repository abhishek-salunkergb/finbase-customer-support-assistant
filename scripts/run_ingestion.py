"""CLI entrypoint to run the Phase 2 PDF ingestion and data-quality pipeline."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.logging import configure_logging  # noqa: E402
from app.ingestion.pipeline import run_ingestion_pipeline  # noqa: E402


def main() -> int:
    configure_logging(level="INFO", log_format="text")
    result = run_ingestion_pipeline(
        raw_dir=PROJECT_ROOT / "data" / "raw",
        processed_dir=PROJECT_ROOT / "data" / "processed",
        structured_dir=PROJECT_ROOT / "data" / "structured",
        docs_dir=PROJECT_ROOT / "docs",
        write_outputs=True,
    )
    print(
        f"Ingestion complete: docs={len(result.documents)}, pages={len(result.pages)}, "
        f"sections={len(result.sections)}, tables={len(result.tables)}, "
        f"clauses={len(result.clauses)}, dedup_groups={len(result.deduplication_records)}, "
        f"issues={len(result.issues)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
