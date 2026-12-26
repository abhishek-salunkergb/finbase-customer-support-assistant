"""CLI script to run the deterministic Phase 3 retrieval evaluation."""

import json
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import build_service_container
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.evaluation.runner import evaluate_retrieval_pipeline


def main() -> int:
    """Execute Dense vs BM25 vs Hybrid RRF evaluation and print summary metrics."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    container = build_service_container(settings)
    try:
        artifact = evaluate_retrieval_pipeline(
            settings=settings,
            hybrid_retriever=container.hybrid_retriever,
            retrieval_service=container.retrieval_service,
        )
        summary = {
            "dataset_name": artifact.dataset_name,
            "total_queries": artifact.total_queries,
            "methods": {
                name: report.overall.model_dump()
                for name, report in artifact.methods.items()
            },
            "policy_safety": {
                "conflict_surfacing_rate": artifact.policy_safety.conflict_surfacing_rate,
                "uncertainty_flag_rate": artifact.policy_safety.uncertainty_flag_rate,
                "missing_section_warning_rate": artifact.policy_safety.missing_section_warning_rate,
            },
        }
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        container.close()


if __name__ == "__main__":
    raise SystemExit(main())
