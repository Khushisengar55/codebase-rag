"""Automated tests for Gemini RAG Answer Generation & Grounded Citations (Phase 5).

Tests:
- RAG question answering with mocked Gemini client.
- Strict backend citation extraction and verification.
- Invalid citation marker rejection (e.g. [Source 99]).
- Insufficient context handling ("The repository does not provide enough evidence...").
- Unknown repository handling.
- Empty retrieval results handling.
- Repository isolation during retrieval.
- API endpoint validation (POST /api/chat): missing repo_id, empty question.
- Malformed model response handling.
- Gemini API error propagation.
"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import HTTPException

from app.schemas import ChatRequest, ChatResponse, CodeChunk, RetrievedChunk
from app.services.embeddings import LocalEmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.rag import RAGService, INSUFFICIENT_EVIDENCE_PHRASE
from app.routers.chat import chat_endpoint


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------

class MockGroqResponse:
    """Mock for Groq chat.completions.create response."""

    def __init__(self, text: str):
        msg = MagicMock()
        msg.content = text
        choice = MagicMock()
        choice.message = msg
        self.choices = [choice]


def make_mock_embedding_service(dimension: int = 4):
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dimension
    mock_st.encode.side_effect = lambda texts, **kwargs: np.full((len(texts), dimension), 0.2, dtype=np.float32)
    return LocalEmbeddingService(model_instance=mock_st)


def make_sample_retrieved_chunk(
    repo_id: str,
    file_path: str,
    start_line: int,
    end_line: int,
    content: str,
    symbol_name: str | None = "my_func",
    chunk_id: str = "chunk_1",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language="Python",
        symbol_name=symbol_name,
        symbol_type="function",
        start_line=start_line,
        end_line=end_line,
        content=content,
        distance=0.15,
    )


# ---------------------------------------------------------------------------
# Test RAG Service & Grounded Citations
# ---------------------------------------------------------------------------

class TestRAGService:

    def test_successful_answer_with_valid_citations(self, tmp_path: Path):
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="auth.py",
            language="Python",
            symbol_name="login",
            symbol_type="function",
            start_line=10,
            end_line=25,
            content="def login(user, password):\n    return token\n",
        )
        chunk2 = CodeChunk(
            chunk_id="c2",
            repo_id="test_repo",
            file_path="config.py",
            language="Python",
            symbol_name="SECRET",
            symbol_type="block",
            start_line=1,
            end_line=3,
            content="SECRET = 'abc'\n",
        )
        vstore.upsert_chunks([chunk1, chunk2], [[0.2] * 4, [0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.return_value = MockGroqResponse(
            "Authentication is handled by the `login` function in [Source 1], which uses the secret in [Source 2]."
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(
            repo_id="test_repo",
            question="How does login work?",
            top_k=2,
        )

        assert response.repo_id == "test_repo"
        assert response.retrieved_chunks_count == 2
        assert len(response.citations) == 2

        # Check Citation 1
        c1 = response.citations[0]
        assert c1.citation_id == 1
        assert c1.file_path == "auth.py"
        assert c1.start_line == 10
        assert c1.end_line == 25
        assert c1.symbol_name == "login"
        assert c1.chunk_id == "c1"

        # Check Citation 2
        c2 = response.citations[1]
        assert c2.citation_id == 2
        assert c2.file_path == "config.py"
        assert c2.start_line == 1
        assert c2.end_line == 3
        assert c2.chunk_id == "c2"

    def test_invalid_citation_rejection(self, tmp_path: Path):
        """Verify invalid citation marker (e.g. [Source 99]) is rejected and not returned."""
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="main.py",
            language="Python",
            symbol_name="main",
            symbol_type="function",
            start_line=1,
            end_line=5,
            content="def main(): pass",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        # Model returns [Source 1] (valid) and [Source 99] (invalid)
        mock_groq = MagicMock()
        mock_groq.chat.completions.create.return_value = MockGroqResponse(
            "The entrypoint is defined in [Source 1], and helper in [Source 99]."
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(
            repo_id="test_repo",
            question="Where is main?",
            top_k=1,
        )

        # Only [Source 1] should be in citations
        assert len(response.citations) == 1
        assert response.citations[0].citation_id == 1
        assert response.citations[0].file_path == "main.py"
        # [Source 99] marker should be stripped from answer text
        assert "[Source 99]" not in response.answer

    def test_insufficient_evidence_response_has_no_citations(self, tmp_path: Path):
        """Verify that when the model indicates insufficient evidence, zero citations are attached."""
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="unrelated.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=2,
            content="x = 1\n",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.return_value = MockGroqResponse(
            INSUFFICIENT_EVIDENCE_PHRASE
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(
            repo_id="test_repo",
            question="What is the database password?",
        )

        assert INSUFFICIENT_EVIDENCE_PHRASE in response.answer
        assert response.citations == []

    def test_unknown_repository_returns_helpful_message(self, tmp_path: Path):
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        rag = RAGService(vector_store=vstore, embedding_service=emb_svc)
        response = rag.answer_question(
            repo_id="non_existent_repo",
            question="How does this work?",
        )

        assert "has no indexed code chunks or is not found" in response.answer
        assert response.citations == []
        assert response.retrieved_chunks_count == 0

    def test_malformed_empty_model_response(self, tmp_path: Path):
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=1,
            content="a = 1",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.return_value = MockGroqResponse("")

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(
            repo_id="test_repo",
            question="What is a?",
        )

        assert INSUFFICIENT_EVIDENCE_PHRASE in response.answer
        assert response.citations == []

    def test_gemini_api_error_raises_runtime_error(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=1,
            content="a = 1",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError("503 Service Unavailable")

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError, match="Groq generation call failed"):
            rag.answer_question(repo_id="test_repo", question="Tell me about a")

        # Verified retry exhaustion after 3 attempts
        assert mock_groq.chat.completions.create.call_count == 3

    def test_transient_503_recovery(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name="a",
            symbol_type="variable",
            start_line=1,
            end_line=1,
            content="a = 42",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        # Fail first with 503, succeed on second attempt
        mock_groq.chat.completions.create.side_effect = [
            RuntimeError("503 UNAVAILABLE: Model experiencing high demand"),
            MockGroqResponse("The value of a is 42 [Source 1]."),
        ]

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(repo_id="test_repo", question="What is a?")
        assert "42" in response.answer
        assert len(response.citations) == 1
        assert mock_groq.chat.completions.create.call_count == 2

    def test_429_retry_delay_handling(self, tmp_path: Path, monkeypatch):
        sleep_durations = []
        monkeypatch.setattr("time.sleep", lambda s: sleep_durations.append(s))
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name="b",
            symbol_type="variable",
            start_line=1,
            end_line=1,
            content="b = 100",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED. {'error': {'message': 'Please retry after 2.5 seconds'}}"),
            MockGroqResponse("The value of b is 100 [Source 1]."),
        ]

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question(repo_id="test_repo", question="What is b?")
        assert "100" in response.answer
        assert mock_groq.chat.completions.create.call_count == 2
        assert len(sleep_durations) == 1
        # Sleep duration should be approximately 2.5 + jitter (0.1-0.5)
        assert 2.5 <= sleep_durations[0] <= 3.1

    def test_429_excessive_retry_delay_fails_fast(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=1,
            content="c = 200",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError(
            "429 RESOURCE_EXHAUSTED. {'retryDelay': '120s'}"
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError, match="exceeding maximum wait limit"):
            rag.answer_question(repo_id="test_repo", question="What is c?")

        # Fails immediately on first attempt without waiting or retrying
        assert mock_groq.chat.completions.create.call_count == 1

    def test_permanent_error_fails_immediately_without_retry(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=1,
            content="d = 300",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError(
            "401 UNAUTHENTICATED: API_KEY_INVALID"
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError, match="Groq generation call failed"):
            rag.answer_question(repo_id="test_repo", question="What is d?")

        # Should NOT retry permanent authentication errors
        assert mock_groq.chat.completions.create.call_count == 1

    def test_api_key_sanitization_in_generation_error(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk1 = CodeChunk(
            chunk_id="c1",
            repo_id="test_repo",
            file_path="a.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=1,
            content="e = 400",
        )
        vstore.upsert_chunks([chunk1], [[0.2] * 4])

        fake_key = "gsk_FakeSecretKeyForTesting1234567890"
        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError(
            f"403 PERMISSION_DENIED: Request failed for api_key={fake_key}"
        )

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError) as exc_info:
            rag.answer_question(repo_id="test_repo", question="What is e?")

        err_str = str(exc_info.value)
        assert fake_key not in err_str
        assert "[REDACTED" in err_str

    def test_timeout_retry_and_recovery(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk = CodeChunk(
            chunk_id="c_timeout",
            repo_id="test_repo",
            file_path="timeout_test.py",
            language="Python",
            symbol_name="timeout_fn",
            symbol_type="function",
            start_line=1,
            end_line=5,
            content="def timeout_fn():\n    return 'ok'",
        )
        vstore.upsert_chunks([chunk], [[0.2] * 4])

        mock_groq = MagicMock()
        # First attempt times out, second attempt succeeds
        mock_groq.chat.completions.create.side_effect = [
            RuntimeError("ConnectTimeout: Request timed out after 45000ms"),
            MockGroqResponse("The function returns ok [Source 1]."),
        ]

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
            timeout_ms=45000,
        )

        resp = rag.answer_question(repo_id="test_repo", question="What does timeout_fn return?")
        assert "returns ok" in resp.answer
        assert len(resp.citations) == 1
        assert mock_groq.chat.completions.create.call_count == 2

    def test_timeout_retry_exhaustion(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        emb_svc = make_mock_embedding_service()

        chunk = CodeChunk(
            chunk_id="c_timeout2",
            repo_id="test_repo",
            file_path="timeout_test.py",
            language="Python",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=2,
            content="x = 1",
        )
        vstore.upsert_chunks([chunk], [[0.2] * 4])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError("httpx.ConnectTimeout: timed out")

        rag = RAGService(
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError, match="Groq generation call failed"):
            rag.answer_question(repo_id="test_repo", question="What is x?")

        assert mock_groq.chat.completions.create.call_count == 3

    def test_generation_config_defaults(self):
        rag = RAGService(timeout_ms=45000)
        assert rag.generation_provider == "groq"
        assert rag.model == "openai/gpt-oss-20b"
        assert rag.timeout_ms == 45000

    def test_context_whitespace_optimization(self):
        rag = RAGService()
        chunk = RetrievedChunk(
            chunk_id="c_ws",
            repo_id="test_repo",
            file_path="src/utils.py",
            language="Python",
            symbol_name="calc",
            symbol_type="function",
            start_line=10,
            end_line=20,
            content="\n\n\ndef calc():\n\n\n\n    return 42\n\n\n",
        )
        ctx = rag._format_context([chunk])
        assert "[Source 1] file: src/utils.py (lines 10-20, symbol: calc)" in ctx
        # 3+ empty lines should be collapsed to 2, edge newlines stripped
        assert "def calc():\n\n    return 42" in ctx
        assert "\n\n\n\n" not in ctx


# ---------------------------------------------------------------------------
# Test API Endpoint (POST /api/chat)
# ---------------------------------------------------------------------------

class TestChatEndpoint:

    def test_missing_repo_id_raises_http_400(self):
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(ChatRequest(repo_id="", question="Hello"))
        assert exc_info.value.status_code == 400
        assert "repo_id is required" in exc_info.value.detail

    def test_empty_question_raises_http_400(self):
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(ChatRequest(repo_id="r1", question="   "))
        assert exc_info.value.status_code == 400
        assert "question is required" in exc_info.value.detail

    def test_successful_chat_endpoint_response(self, monkeypatch):
        mock_rag = MagicMock()
        mock_rag.answer_question.return_value = ChatResponse(
            answer="CORS is set to allow http://localhost:5173 [Source 1].",
            citations=[],
            retrieved_chunks_count=1,
            repo_id="repo123",
        )

        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        req = ChatRequest(repo_id="repo123", question="What is CORS?")
        res = chat_endpoint(req)

        assert res.repo_id == "repo123"
        assert "CORS" in res.answer
        assert res.retrieved_chunks_count == 1

    def test_chat_endpoint_graceful_503_error(self, monkeypatch):
        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = RuntimeError(
            "Gemini generation call failed: 503 UNAVAILABLE. {'error': {'code': 503, 'message': 'The model is overloaded. Please try again later.', 'status': 'UNAVAILABLE'}}"
        )
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        req = ChatRequest(repo_id="repo123", question="What is CORS?")
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(req)

        assert exc_info.value.status_code == 503
        assert "experiencing high demand" in exc_info.value.detail
        assert "503" not in exc_info.value.detail
        assert "{'error'" not in exc_info.value.detail

    def test_chat_endpoint_graceful_504_error(self, monkeypatch):
        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = RuntimeError(
            "Gemini generation call failed: 504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}"
        )
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        req = ChatRequest(repo_id="repo123", question="What is CORS?")
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(req)

        assert exc_info.value.status_code == 504
        assert "timed out" in exc_info.value.detail or "took too long" in exc_info.value.detail
        assert "504" not in exc_info.value.detail
        assert "DEADLINE_EXCEEDED" not in exc_info.value.detail
        assert "{'error'" not in exc_info.value.detail

    def test_chat_endpoint_graceful_429_error(self, monkeypatch):
        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = RuntimeError(
            "Gemini generation call failed: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded', 'status': 'RESOURCE_EXHAUSTED'}}"
        )
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        req = ChatRequest(repo_id="repo123", question="What is CORS?")
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(req)

        assert exc_info.value.status_code == 429
        assert "rate limit" in exc_info.value.detail.lower() or "quota" in exc_info.value.detail.lower()

    def test_chat_endpoint_sanitizes_api_key_and_internal_details(self, monkeypatch):
        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = RuntimeError(
            "Groq generation call failed: key=gsk_FakeSecretKey1234567890abcd Internal server payload {'stack': 'leak'}"
        )
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        req = ChatRequest(repo_id="repo123", question="What is CORS?")
        with pytest.raises(HTTPException) as exc_info:
            chat_endpoint(req)

        assert exc_info.value.status_code == 500
        assert "gsk_" not in exc_info.value.detail
        assert "FakeSecretKey" not in exc_info.value.detail
        assert "{'stack'" not in exc_info.value.detail

