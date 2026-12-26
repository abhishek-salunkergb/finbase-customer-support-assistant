"""Optional manual live integration check for Phase 4 POST /api/v1/chat with Gemini."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402


def main() -> int:
    settings = get_settings()
    if not settings.has_gemini_api_key:
        print(
            "SKIPPED: No GOOGLE_API_KEY or GEMINI_API_KEY configured. "
            "Set one in .env to run the live Gemini integration check."
        )
        return 1

    app = create_app(settings=settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What is the standard daily UPI transaction limit on FinBase?",
                "top_k": 5,
            },
        )
        print("Status:", response.status_code)
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
        return 0 if response.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
