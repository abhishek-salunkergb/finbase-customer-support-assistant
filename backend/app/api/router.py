"""Top-level API router aggregation."""

from fastapi import APIRouter

from .routes.chat import router as chat_router
from .routes.health import router as health_router
from .routes.knowledge import router as knowledge_router
from .routes.retrieval import router as retrieval_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(knowledge_router)
api_router.include_router(retrieval_router)
api_router.include_router(chat_router)
