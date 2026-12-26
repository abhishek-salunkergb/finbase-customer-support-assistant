"""Pydantic v2 schemas for Phase 4 Gemini RAG chat requests and responses."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .knowledge import PolicyConflictRecord
from .retrieval import RetrievalMetadata


ChatStatus = Literal[
    "answered",
    "partially_answered",
    "insufficient_evidence",
    "policy_conflict",
    "uncertain_information",
]


class ChatRequest(BaseModel):
    """Request payload for POST /api/v1/chat and POST /api/v1/chat/stream."""

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    conversation_context: list[str] = Field(default_factory=list, max_length=6)

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace-only.")
        return cleaned


class SourceCitation(BaseModel):
    """Traceable source citation built strictly from retrieved policy metadata."""

    model_config = ConfigDict(frozen=True)

    citation_number: int | None = None
    document_name: str
    document_code: str
    section_number: str
    section_title: str
    page_number: int
    clause_id: str
    excerpt: str
    effective_date: str | None = None
    retrieval_methods: list[str] = Field(default_factory=list)
    is_uncertain: bool = False


class ChatResponse(BaseModel):
    """Structured grounded answer response returned by POST /api/v1/chat."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    status: ChatStatus
    citations: list[SourceCitation]
    warnings: list[str] = Field(default_factory=list)
    conflicts: list[PolicyConflictRecord] = Field(default_factory=list)
    follow_up_suggestions: list[str] = Field(default_factory=list)
    model: str
    retrieval_metadata: RetrievalMetadata
