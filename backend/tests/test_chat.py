"""Tests for LangChain Gemini RAG generation, verifiable citations, safety statuses, and POST /api/v1/chat."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
import pytest

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.main import create_app
from app.schemas.chat import ChatRequest
from app.schemas.retrieval import (
    FinancialValueRecord,
    RetrievalMetadata,
    RetrievalSearchResponse,
    RetrievedEvidenceItem,
)
from app.services.answer_service import (
    FINBASE_SYSTEM_PROMPT,
    AnswerService,
    build_gemini_chat_model,
)
from tests.conftest import DeterministicTestEmbeddings


class RecordingFakeChatModel(BaseChatModel):
    """LangChain BaseChatModel double that records prompts and generates deterministic replies."""

    responder: Callable[[list[BaseMessage]], str]
    recorded_prompts: list[list[BaseMessage]] = []

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "recording-fake-gemini"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_prompts.append(list(messages))
        text = self.responder(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _default_responder(messages: list[BaseMessage]) -> str:
    human_text = str(messages[-1].content)
    if "UNRESOLVED POLICY CONFLICTS" in human_text:
        return (
            "The FinBase policy documents contain conflicting information across the cited "
            "sections regarding this policy term. Both reported values are disclosed."
        )
    if "Quarantined Values:" in human_text:
        return (
            "For FinBase credit cards, contactless tap payments without a PIN are capped at "
            "₹5,000 per transaction. For FinBase savings debit cards, the contactless daily "
            "limit entry ('I5,00,0') is corrupted/quarantined, so an exact amount cannot be confirmed."
        )
    if "MISSING POLICY SECTIONS" in human_text:
        return (
            "The dedicated Reward Points Accrual and Redemption Matrix section is missing from "
            "the supplied documentation, though base card reward rates are listed in Section 1."
        )
    return "Based on the retrieved FinBase policy documents, here are the applicable terms."


def _isolated_app(
    tmp_path: Path,
    *,
    responder: Callable[[list[BaseMessage]], str] | None = None,
    fake_model: BaseChatModel | None = None,
    google_api_key: str | None = None,
    provide_mock_llm: bool = True,
):
    root = Path(__file__).resolve().parents[2]
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="test",
        LOG_FORMAT="json",
        GOOGLE_API_KEY=google_api_key,
        GEMINI_MODEL="gemini-2.5-flash",
        QDRANT_MODE="local",
        QDRANT_LOCAL_PATH=str(tmp_path / "qdrant"),
        SQLITE_DB_PATH=str(tmp_path / "finbase.db"),
        BM25_INDEX_PATH=str(tmp_path / "bm25.json"),
        PROCESSED_DIR=str(root / "data" / "processed"),
        STRUCTURED_DIR=str(root / "data" / "structured"),
        EMBEDDING_MODEL="test-deterministic-hash-384",
        EMBEDDING_DIMENSION=384,
        RERANKING_ENABLED=False,
    )
    model = (
        fake_model
        if fake_model is not None
        else (
            RecordingFakeChatModel(responder=responder or _default_responder, recorded_prompts=[])
            if provide_mock_llm
            else None
        )
    )
    app = create_app(
        settings=settings,
        embedding_service=DeterministicTestEmbeddings(),
        chat_model=model,
    )
    return app, model


def test_config_and_gemini_builder_api_key_handling() -> None:
    """build_gemini_chat_model supports GOOGLE_API_KEY/GEMINI_API_KEY and fails loudly when missing."""
    no_key = Settings(_env_file=None, ENVIRONMENT="development", GOOGLE_API_KEY=None, GEMINI_API_KEY=None)
    assert no_key.has_gemini_api_key is False
    with pytest.raises(ConfigurationError, match="Gemini API key"):
        build_gemini_chat_model(no_key)

    google_key_settings = Settings(
        _env_file=None,
        ENVIRONMENT="development",
        GOOGLE_API_KEY="test-google-key-placeholder",
        GEMINI_MODEL="gemini-2.5-flash",
    )
    client = build_gemini_chat_model(google_key_settings)
    assert isinstance(client, ChatGoogleGenerativeAI)
    assert client.model == "gemini-2.5-flash"


def test_core_policy_topics_grounded_answers_and_real_citations(tmp_path: Path) -> None:
    """Normal, PL eligibility, CC fees, UPI limits, and FD rates retrieve real evidence & citations."""
    app, fake_llm = _isolated_app(tmp_path)
    assert isinstance(fake_llm, RecordingFakeChatModel)

    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200

        cases = [
            ("Personal loan CIBIL score and FOIR eligibility criteria", "FB-POL-PL-2026-V4", ("720", "55%")),
            ("Compare FinBase Neo, Luxe, and Metal credit card annual membership fees", "FB-POL-CC-2026-V5", ("999", "4,999")),
            ("What is the standard daily UPI transaction limit and 24-hour cooling restriction?", "FB-SOP-PAY-2026-V4", ("1,00,000",)),
            ("What are the Fixed Deposit interest rates for senior citizens?", "FB-POL-FDW-2026-V3", ("0.50%", "8.00%")),
        ]

        for idx, (question, expected_doc_code, expected_tokens) in enumerate(cases):
            resp = client.post("/api/v1/chat", json={"question": question, "top_k": 5})
            assert resp.status_code == 200
            body = resp.json()

            assert body["question"] == question
            assert body["model"] == "gemini-2.5-flash"
            assert body["status"] in {"answered", "policy_conflict", "partially_answered", "uncertain_information"}
            assert len(body["follow_up_suggestions"]) == 3
            assert all(s.endswith("?") and s != question for s in body["follow_up_suggestions"])
            assert expected_doc_code in {c["document_code"] for c in body["citations"]}
            for cit in body["citations"]:
                assert cit["page_number"] >= 1
                assert cit["clause_id"].startswith(cit["document_code"])
                assert len(cit["excerpt"]) > 10

            sent_messages = fake_llm.recorded_prompts[idx]
            assert sent_messages[0].content == FINBASE_SYSTEM_PROMPT
            assert any(tok in str(sent_messages[1].content) for tok in expected_tokens)


def test_missing_evidence_triggers_abstention_without_fabricated_citations() -> None:
    """Empty retrieval abstains safely with insufficient_evidence and zero fabricated citations."""

    class _EmptyRetrievalService:
        def search(self, request: Any) -> RetrievalSearchResponse:
            return RetrievalSearchResponse(
                query=request.query,
                results=[],
                metadata=RetrievalMetadata(
                    normalized_query=request.query,
                    dense_top_k=20,
                    bm25_top_k=20,
                    final_top_k=request.top_k,
                    rrf_k=60,
                    reranking_enabled=False,
                    reranking_applied=False,
                    dense_candidates_found=0,
                    bm25_candidates_found=0,
                    total_unique_candidates=0,
                    filters_applied={},
                    has_any_conflict=False,
                    has_any_uncertainty=False,
                    missing_section_warnings=[],
                ),
            )

    settings = Settings(_env_file=None, ENVIRONMENT="test", GEMINI_MODEL="gemini-2.5-flash")
    fake_llm = RecordingFakeChatModel(responder=_default_responder, recorded_prompts=[])
    service = AnswerService(
        retrieval_service=_EmptyRetrievalService(),  # type: ignore[arg-type]
        settings=settings,
        chat_model=fake_llm,
    )
    resp = service.generate_answer(ChatRequest(question="Does FinBase offer car insurance?"))

    assert resp.status == "insufficient_evidence"
    assert resp.citations == []
    assert len(resp.follow_up_suggestions) == 3
    assert len(fake_llm.recorded_prompts) == 0


def test_out_of_scope_llm_abstention_sets_insufficient_evidence_status(tmp_path: Path) -> None:
    """When retrieved evidence does not answer the query and Gemini abstains, status reflects it."""
    app, _ = _isolated_app(
        tmp_path,
        responder=lambda _msgs: (
            "The requested information is unavailable in the current policy documents."
        ),
    )
    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        resp = client.post(
            "/api/v1/chat",
            json={"question": "Does FinBase offer pet health insurance coverage?", "top_k": 3},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "insufficient_evidence"


def test_policy_conflict_quarantined_value_and_missing_section_responses(tmp_path: Path) -> None:
    """Conflicts, quarantined numerals (I5,00,0), and missing TOC sections trigger explicit safety flags."""
    app, fake_llm = _isolated_app(tmp_path)
    assert isinstance(fake_llm, RecordingFakeChatModel)

    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200

        conf_resp = client.post(
            "/api/v1/chat",
            json={"question": "What is the stamp duty and e-mandate registration fee for personal loans?", "top_k": 5},
        )
        assert conf_resp.status_code == 200
        conf_body = conf_resp.json()
        assert conf_body["status"] == "policy_conflict"
        assert any(c["conflict_id"] == "CONF-PL-MANDATE-001" for c in conf_body["conflicts"])
        cited_ids = {c["clause_id"] for c in conf_body["citations"]}
        assert {"FB-POL-PL-2026-V4-CL-0019", "FB-POL-PL-2026-V4-CL-0295"} <= cited_ids

        q_resp = client.post(
            "/api/v1/chat",
            json={"question": "Compare contactless payment limits on FinBase credit cards versus savings debit cards.", "top_k": 5},
        )
        assert q_resp.status_code == 200
        q_body = q_resp.json()
        assert q_body["status"] == "uncertain_information"
        assert any("I5,00,0" in w and "must not be guessed" in w for w in q_body["warnings"])
        assert any(c["clause_id"] == "FB-POL-SAV-2026-V3-CL-0236" and c["is_uncertain"] for c in q_body["citations"])

        miss_resp = client.post(
            "/api/v1/chat",
            json={"question": "Show the complete Reward Points Accrual and Redemption Matrix from credit card policy.", "top_k": 5},
        )
        assert miss_resp.status_code == 200
        miss_body = miss_resp.json()
        assert miss_body["status"] == "partially_answered"
        assert any("Section 22" in w for w in miss_body["warnings"])


def test_chat_endpoint_validation_missing_key_and_gemini_failure(tmp_path: Path) -> None:
    """Empty questions return 422; missing keys return 500 CONFIGURATION_ERROR; LLM errors mask secrets."""
    app_no_key, _ = _isolated_app(tmp_path / "no_key", provide_mock_llm=False)
    with TestClient(app_no_key) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        assert client.get("/health").status_code == 200
        assert client.post("/api/v1/chat", json={"question": "   ", "top_k": 5}).status_code == 422

        missing_key_resp = client.post("/api/v1/chat", json={"question": "What is the daily UPI limit?"})
        assert missing_key_resp.status_code == 500
        assert missing_key_resp.json()["error_code"] == "CONFIGURATION_ERROR"

    secret_sentinel = "AIza-fake-secret-sentinel-do-not-leak"

    class _FailingChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "failing-gemini"

        def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
            raise RuntimeError(f"Upstream failure for key {secret_sentinel}")

    app_fail, _ = _isolated_app(
        tmp_path / "fail_llm",
        fake_model=_FailingChatModel(),
        google_api_key=secret_sentinel,
    )
    with TestClient(app_fail) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        fail_resp = client.post("/api/v1/chat", json={"question": "What is the daily UPI limit?"})
        assert fail_resp.status_code == 502
        assert fail_resp.json()["error_code"] == "EXTERNAL_SERVICE_ERROR"
        assert secret_sentinel not in fail_resp.text


def test_list_content_extraction_handles_langchain_multimodal_blocks() -> None:
    """AnswerService handles list-of-blocks content format returned by google-genai SDK."""

    class _ListContentModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "list-block-gemini"

        def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
            msg = AIMessage(content=[{"type": "text", "text": "The daily UPI limit is ₹1,00,000."}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

    class _StubRetrieval:
        def search(self, request: Any) -> RetrievalSearchResponse:
            return RetrievalSearchResponse(
                query=request.query,
                results=[
                    RetrievedEvidenceItem(
                        clause_id="FB-SOP-PAY-2026-V4-CL-0001",
                        document_id="FB-SOP-PAY-2026-V4",
                        document_code="FB-SOP-PAY-2026-V4",
                        document_title="FinBase Payments SOP",
                        source_filename="sample_2.pdf",
                        section_number="1",
                        section_title="UPI Limits",
                        clause_type="rule",
                        page_number=1,
                        effective_date="2026-10-01",
                        original_text="Standard Daily UPI Limit: Up to ₹1,00,000 per calendar day.",
                        normalized_text="Standard Daily UPI Limit: Up to ₹1,00,000 per calendar day.",
                        dense_score=0.9,
                        dense_rank=1,
                        bm25_score=10.0,
                        bm25_rank=1,
                        rrf_score=0.03,
                        retrieval_methods=["dense", "bm25"],
                        quality_status="verified",
                        is_uncertain=False,
                        uncertainty_reasons=[],
                        has_unresolved_conflict=False,
                        conflict_ids=[],
                        conflicts=[],
                        financial_values=[
                            FinancialValueRecord(
                                financial_value_id="FV-1",
                                clause_id="FB-SOP-PAY-2026-V4-CL-0001",
                                value_type="currency",
                                original_value="₹1,00,000",
                                normalized_value="₹1,00,000",
                                currency="INR",
                                amount="100000",
                                unit="per_day",
                                period="daily",
                                is_uncertain=False,
                                source_page=1,
                            )
                        ],
                    )
                ],
                metadata=RetrievalMetadata(
                    normalized_query=request.query,
                    dense_top_k=20,
                    bm25_top_k=20,
                    final_top_k=request.top_k,
                    rrf_k=60,
                    reranking_enabled=False,
                    reranking_applied=False,
                    dense_candidates_found=1,
                    bm25_candidates_found=1,
                    total_unique_candidates=1,
                    filters_applied={},
                    has_any_conflict=False,
                    has_any_uncertainty=False,
                    missing_section_warnings=[],
                ),
            )

    service = AnswerService(
        retrieval_service=_StubRetrieval(),  # type: ignore[arg-type]
        settings=Settings(_env_file=None, ENVIRONMENT="test", GEMINI_MODEL="gemini-2.5-flash"),
        chat_model=_ListContentModel(),
    )
    resp = service.generate_answer(ChatRequest(question="What is the daily UPI limit?"))
    assert resp.status == "answered"
    assert resp.answer == "The daily UPI limit is ₹1,00,000."
    assert len(resp.citations) == 1
    assert len(resp.follow_up_suggestions) == 3
    assert resp.citations[0].clause_id == "FB-SOP-PAY-2026-V4-CL-0001"


def test_parse_follow_up_suggestions_strips_delimiter_cleanly() -> None:
    """FOLLOW_UP_SUGGESTIONS block is parsed into 3 suggestions without leaking into answer text."""
    from app.services.answer_service import parse_answer_and_suggestions

    raw = (
        "The standard daily UPI limit is **₹1,00,000**.\n\n"
        "FOLLOW_UP_SUGGESTIONS:\n"
        "- What happens after a UPI PIN reset?\n"
        "- How many outbound UPI payments are allowed per day?\n"
        "- What is the settlement timeline for a failed UPI payment?"
    )
    answer, parsed = parse_answer_and_suggestions(raw)
    assert answer == "The standard daily UPI limit is **₹1,00,000**."
    assert len(parsed) == 3
    assert parsed[0] == "What happens after a UPI PIN reset?"


def test_inline_citations_filter_and_renumber_irrelevant_passages(tmp_path: Path) -> None:
    """When Gemini cites specific [n] sources, un-cited distractors are pruned and markers stay 1-to-1."""
    app, _ = _isolated_app(
        tmp_path,
        responder=lambda _msgs: (
            "The standard daily UPI limit is **₹1,00,000** [2].\n\n"
            "FOLLOW_UP_SUGGESTIONS:\n"
            "- What is the limit after a PIN reset?\n"
            "- How many outbound transactions are allowed daily?\n"
            "- What is the failed transaction SLA?"
        ),
    )
    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        resp = client.post("/api/v1/chat", json={"question": "What is the standard daily UPI limit?", "top_k": 5})
        assert resp.status_code == 200
        body = resp.json()
        assert "[1]" in body["answer"]
        assert body["citations"][0]["citation_number"] == 1
        assert len(body["citations"]) < 5


def test_chat_stream_endpoint_streams_tokens_and_final_payload(tmp_path: Path) -> None:
    """POST /api/v1/chat/stream emits progressive token deltas followed by a final done event."""
    app, _ = _isolated_app(
        tmp_path,
        responder=lambda _msgs: (
            "Daily UPI payments are capped at **₹1,00,000** [1].\n\n"
            "FOLLOW_UP_SUGGESTIONS:\n"
            "- What happens after a UPI PIN reset?\n"
            "- How many transactions are allowed per 24 hours?\n"
            "- What is the compensation for a delayed reversal?"
        ),
    )
    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"question": "What is the daily UPI limit?", "top_k": 5},
        ) as resp:
            assert resp.status_code == 200
            raw_sse = "".join(resp.iter_text())

        assert "event: token" in raw_sse
        assert "event: done" in raw_sse
        assert "FOLLOW_UP_SUGGESTIONS" not in raw_sse.split("event: done")[0]


def test_stream_preserves_chunk_whitespace_and_multi_citation_markers() -> None:
    """Chunk text extraction with strip=False preserves spaces and [2, 3] remaps cleanly."""
    from langchain_core.messages import AIMessageChunk
    from app.services.answer_service import extract_message_text, select_and_renumber_citations

    chunks = [AIMessageChunk(content="Here"), AIMessageChunk(content=" are"), AIMessageChunk(content=" limits.")]
    assert "".join(extract_message_text(c, strip=False) for c in chunks) == "Here are limits."

    # Verify [2, 3] remapping removes brackets safely
    from app.schemas.retrieval import RetrievedEvidenceItem

    items = [
        RetrievedEvidenceItem(
            clause_id=f"FB-SOP-PAY-2026-V4-CL-000{i}",
            document_id="FB-SOP-PAY-2026-V4",
            document_code="FB-SOP-PAY-2026-V4",
            document_title="FinBase Payments SOP",
            source_filename="sample_2.pdf",
            section_number="1",
            section_title="UPI Limits",
            clause_type="rule",
            page_number=1,
            original_text=f"Text {i}",
            normalized_text=f"Text {i}",
            rrf_score=0.03,
            retrieval_methods=["dense"],
            quality_status="verified",
            is_uncertain=False,
        )
        for i in (1, 2, 3)
    ]
    remapped, cits = select_and_renumber_citations("Limit is ₹1,00,000 [2, 3].", items)
    assert remapped == "Limit is ₹1,00,000 [1][2]."
    assert [c.citation_number for c in cits] == [1, 2]


def test_unrelated_out_of_scope_question_returns_clean_abstention(tmp_path: Path) -> None:
    """Completely unrelated questions return insufficient_evidence with zero sources, conflicts, or warnings."""
    app, fake_llm = _isolated_app(tmp_path)
    assert isinstance(fake_llm, RecordingFakeChatModel)

    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        resp = client.post(
            "/api/v1/chat",
            json={"question": "Who won the latest ICC Cricket World Cup?", "top_k": 5},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "insufficient_evidence"
        assert body["citations"] == []
        assert body["warnings"] == []
        assert body["conflicts"] == []
        assert len(body["follow_up_suggestions"]) == 3
        assert len(fake_llm.recorded_prompts) == 0


def test_pl_eligibility_fd_five_tenures_and_upi_cooling_retrieve_complete_clauses(tmp_path: Path) -> None:
    """Section-completeness expansion supplies all PL eligibility fields, all 5 FD tenures, UPI cooling, and UPI SLA conflicts."""
    app, fake_llm = _isolated_app(tmp_path)
    assert isinstance(fake_llm, RecordingFakeChatModel)

    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200

        pl_resp = client.post(
            "/api/v1/chat",
            json={
                "question": (
                    "What are the minimum eligibility criteria for a salaried person applying for a "
                    "FinBase personal loan? Include age, income, employment experience, credit score, and FOIR."
                ),
                "top_k": 5,
            },
        )
        assert pl_resp.status_code == 200
        pl_prompt = str(fake_llm.recorded_prompts[0][1].content)
        for token in ("21 years", "58 years", "60 years", "25,000", "6 months", "12 months", "720", "55%"):
            assert token in pl_prompt, f"Missing PL eligibility token {token!r}"

        fd_resp = client.post(
            "/api/v1/chat",
            json={
                "question": "What are the FD interest rates for regular and senior citizens across all available tenure categories?",
                "top_k": 5,
            },
        )
        assert fd_resp.status_code == 200
        fd_prompt = str(fake_llm.recorded_prompts[1][1].content)
        for bucket in (
            "7 days to 180 days",
            "181 days to 364 days",
            "1 year to less than 2 years",
            "2 years to 3 years",
            "3 years to 5 years",
        ):
            assert bucket in fd_prompt, f"Missing FD tenure bucket {bucket!r}"

        upi_resp = client.post(
            "/api/v1/chat",
            json={
                "question": (
                    "What are the daily UPI transaction limits, maximum number of transactions, "
                    "and restrictions for newly linked bank accounts or PIN resets?"
                ),
                "top_k": 5,
            },
        )
        assert upi_resp.status_code == 200
        upi_prompt = str(fake_llm.recorded_prompts[2][1].content)
        for token in ("1,00,000", "20 outbound", "links a new bank account", "5,000", "24 hours"):
            assert token in upi_prompt, f"Missing UPI token {token!r}"

        sla_resp = client.post(
            "/api/v1/chat",
            json={"question": "What is the failed UPI transaction reversal SLA and compensation?", "top_k": 5},
        )
        assert sla_resp.status_code == 200
        sla_body = sla_resp.json()
        assert sla_body["status"] == "policy_conflict"
        assert any(c["conflict_id"] == "CONF-PAY-SLA-001" for c in sla_body["conflicts"])


def test_savings_interest_query_does_not_trigger_fd_missing_section(tmp_path: Path) -> None:
    """Savings account interest slab queries must not trigger FD Section 21 missing-section warnings."""
    app, _ = _isolated_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/v1/knowledge/index", json={"rebuild": False}).status_code == 200
        resp = client.post(
            "/api/v1/chat",
            json={"question": "What are the savings account interest rate slabs?", "top_k": 5},
        )
        assert resp.status_code == 200
        assert not any("Fixed Deposit" in w for w in resp.json()["warnings"])
