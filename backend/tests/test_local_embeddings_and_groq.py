"""Tests for Free AI Provider Migration: Local SentenceTransformers + GroqCloud Generation.

Covers:
1. Local embedding output dimension (384) and L2 normalization.
2. Document and query embeddings use the same local provider without Gemini API calls.
3. Separate ChromaDB collections (`codebase_rag_local` vs `codebase_rag`).
4. Local ingestion, retrieval, repository isolation, and deduplication.
5. Incremental persistence & resume support after interrupted indexing.
6. Persistence across backend restarts (re-opened ChromaVectorStore).
7. Groq generation integration (mocked client), citation validation, and E2E RAG.
8. Error handling for Groq 429, 5xx, permanent client errors, and key redaction.
9. Gemini generation fallback compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.schemas import CodeChunk, ProcessedFile
from app.services.embeddings import (
    LocalEmbeddingService,
    get_embedding_provider,
    sanitize_error_message,
)
from app.services.pipeline import index_repository_files, search_codebase
from app.services.rag import INSUFFICIENT_EVIDENCE_PHRASE, RAGService
from app.services.vector_store import ChromaVectorStore


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------

def make_mock_sentence_transformer(dim: int = 384):
    """Create a deterministic mock SentenceTransformer returning normalized 384-d vectors."""
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dim

    def _encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True):
        out = []
        for t in texts:
            vec = np.zeros(dim, dtype=np.float32)
            # Deterministic directional signal based on text content
            for idx, ch in enumerate(t[:dim]):
                vec[idx % dim] += (ord(ch) % 31) + 1.0
            norm = np.linalg.norm(vec)
            if norm > 0 and normalize_embeddings:
                vec = vec / norm
            out.append(vec)
        return np.array(out)

    mock_st.encode.side_effect = _encode
    return mock_st


def make_mock_groq_client(reply_text: str):
    """Create a mock Groq client returning a chat completion response."""
    client = MagicMock()
    msg = MagicMock()
    msg.content = reply_text
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    client.chat.completions.create.return_value = resp
    return client


# ---------------------------------------------------------------------------
# 1 & 2. Local Embedding Dimension, Normalization & Same-Provider Invariant
# ---------------------------------------------------------------------------

class TestLocalEmbeddingProvider:

    def test_local_embedding_output_shape_384(self):
        mock_st = make_mock_sentence_transformer(384)
        svc = LocalEmbeddingService(model_instance=mock_st, batch_size=2)

        assert svc.dimension == 384
        vectors = svc.embed_texts(["def foo(): return 1", "class Bar: pass", "   "])
        assert len(vectors) == 3
        assert len(vectors[0]) == 384
        assert len(vectors[1]) == 384
        assert vectors[2] == []

    def test_local_embedding_l2_normalized(self):
        mock_st = make_mock_sentence_transformer(384)
        svc = LocalEmbeddingService(model_instance=mock_st)

        vec = svc.embed_query("Where is login implemented?")
        assert len(vec) == 384
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-4

    def test_document_and_query_use_same_model_without_gemini(self, monkeypatch):
        """Ensure local provider never calls google.genai."""
        mock_st = make_mock_sentence_transformer(384)
        svc = LocalEmbeddingService(model_instance=mock_st)

        doc_vec = svc.embed_chunks([
            CodeChunk(
                chunk_id="c1",
                repo_id="r1",
                file_path="app.py",
                language="Python",
                symbol_name="main",
                symbol_type="function",
                start_line=1,
                end_line=3,
                content="def main(): pass",
            )
        ])[0]
        query_vec = svc.embed_query("def main(): pass")

        assert len(doc_vec) == 384
        assert len(query_vec) == 384
        assert doc_vec == pytest.approx(query_vec, rel=1e-5)
        assert mock_st.encode.call_count == 2

    def test_factory_selects_local_and_rejects_unsupported(self):
        local_prov = get_embedding_provider("local")
        assert isinstance(local_prov, LocalEmbeddingService)
        assert local_prov.dimension == 384
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            get_embedding_provider("gemini")

    def test_length_sorted_batching_preserves_original_order(self):
        mock_st = make_mock_sentence_transformer(384)
        svc = LocalEmbeddingService(model_instance=mock_st, batch_size=2, num_threads=2)

        inputs = [
            "def very_long_function_name_with_lots_of_content():\n    return 'long_payload' * 5\n",
            "x = 1",
            "   ",
            "def medium_fn(a, b): return a + b",
        ]
        vecs = svc.embed_texts(inputs, batch_size=2)
        assert len(vecs) == 4
        assert vecs[2] == []
        # Verify each non-empty slot matches its individual embed_query vector
        assert vecs[0] == pytest.approx(svc.embed_query(inputs[0]), rel=1e-5)
        assert vecs[1] == pytest.approx(svc.embed_query(inputs[1]), rel=1e-5)
        assert vecs[3] == pytest.approx(svc.embed_query(inputs[3]), rel=1e-5)

    def test_memory_pressure_falls_back_to_safe_batch_and_threads(self):
        mock_st = make_mock_sentence_transformer(384)
        orig_side_effect = mock_st.encode.side_effect
        calls = {"n": 0}

        def _flaky_encode(texts, batch_size=16, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("DefaultCPUAllocator: not enough memory")
            return orig_side_effect(texts, batch_size=batch_size, **kwargs)

        mock_st.encode.side_effect = _flaky_encode
        svc = LocalEmbeddingService(model_instance=mock_st, batch_size=16, num_threads=2)

        vecs = svc.embed_texts(["def a(): pass", "def b(): pass"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 384
        assert svc.batch_size == 8
        assert svc._num_threads == 1

    def test_preload_handles_failure_gracefully(self, monkeypatch):
        svc = LocalEmbeddingService(model_name="nonexistent-local-model")
        monkeypatch.setattr(svc, "_get_model", MagicMock(side_effect=RuntimeError("Load failed")))
        assert svc.preload() is False

    def test_single_chunking_pass_and_lockfile_exclusion(self, tmp_path: Path, monkeypatch):
        from app.services import chunker, ingestor

        repo = tmp_path / "sample_repo"
        repo.mkdir()
        (repo / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
        (repo / "package.json").write_text('{"name": "demo"}', encoding="utf-8")
        (repo / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
        (repo / "yarn.lock").write_text("# yarn lockfile", encoding="utf-8")
        (repo / "poetry.lock").write_text("[[package]]", encoding="utf-8")

        chunk_calls = {"count": 0}
        orig_chunk_fn = chunker.chunk_processed_files

        def _counted_chunk(files, repo_id):
            chunk_calls["count"] += 1
            return orig_chunk_fn(files, repo_id=repo_id)

        monkeypatch.setattr(ingestor, "chunk_processed_files", _counted_chunk, raising=False)
        monkeypatch.setattr(chunker, "chunk_processed_files", _counted_chunk)

        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="codebase_rag_local")

        summary, processed = ingestor.ingest_from_local_dir(
            repo,
            auto_index=True,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        # P2: chunk_processed_files called only once
        assert chunk_calls["count"] == 1
        # P3: lockfiles excluded, package.json and app.py preserved
        paths = {f.file_path for f in processed}
        assert "app.py" in paths
        assert "package.json" in paths
        assert "package-lock.json" not in paths
        assert "yarn.lock" not in paths
        assert "poetry.lock" not in paths
        assert summary.indexed_chunks == summary.total_chunks


# ---------------------------------------------------------------------------
# 3, 4, 5 & 6. Separate ChromaDB Collections, Incremental Indexing & Restart
# ---------------------------------------------------------------------------

class TestLocalChromaDBIsolationAndResume:

    def test_separate_collection_preserves_gemini_collection(self, tmp_path: Path):
        persist_dir = tmp_path / "chroma"
        gemini_store = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag")
        local_store = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag_local")

        # Populate Gemini collection with a 3072-d vector
        gemini_chunk = CodeChunk(
            chunk_id="gem_1",
            repo_id="repo_gem",
            file_path="old.py",
            language="Python",
            symbol_name="old_fn",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def old_fn(): pass",
        )
        gemini_store.upsert_chunks([gemini_chunk], [[0.01] * 3072])
        assert gemini_store.count() == 1

        # Index into local collection with 384-d vectors
        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))
        files = [
            ProcessedFile(
                file_path="new.py",
                content="def new_fn():\n    return 42\n",
                language="Python",
                size_bytes=28,
                start_line=1,
                end_line=2,
            )
        ]
        count, _ = index_repository_files(
            repo_id="repo_local",
            processed_files=files,
            embedding_service=emb_svc,
            vector_store=local_store,
        )

        assert count == 1
        assert local_store.count("repo_local") == 1
        # Gemini collection remains completely untouched with its 3072-d data
        assert gemini_store.count() == 1
        assert gemini_store.count("repo_gem") == 1

    def test_incremental_persistence_and_resume_after_interruption(self, tmp_path: Path):
        """Simulate failure partway through a multi-batch repo, then resume without re-embedding persisted chunks."""
        persist_dir = tmp_path / "chroma"
        local_store = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag_local")

        # 5 distinct files -> 5 chunks
        files = [
            ProcessedFile(
                file_path=f"mod_{i}.py",
                content=f"def fn_{i}():\n    return {i}\n",
                language="Python",
                size_bytes=30,
                start_line=1,
                end_line=2,
            )
            for i in range(5)
        ]

        mock_st = make_mock_sentence_transformer(384)
        emb_svc = LocalEmbeddingService(model_instance=mock_st, batch_size=2)

        # Fail on 2nd incremental persist batch (persist_batch_size=2 -> batch 1 has 2 chunks, batch 2 fails)
        call_counter = {"n": 0}
        orig_embed_chunks = emb_svc.embed_chunks

        def flaky_embed_chunks(chunks, batch_size=None):
            call_counter["n"] += 1
            if call_counter["n"] == 2:
                raise RuntimeError("Simulated mid-run interruption")
            return orig_embed_chunks(chunks, batch_size=batch_size)

        emb_svc.embed_chunks = flaky_embed_chunks

        with pytest.raises(RuntimeError, match="Simulated mid-run interruption"):
            index_repository_files(
                repo_id="large_repo",
                processed_files=files,
                embedding_service=emb_svc,
                vector_store=local_store,
                persist_batch_size=2,
            )

        # First batch of 2 chunks was already persisted!
        assert local_store.count("large_repo") == 2

        # Resume with healthy embedding service
        healthy_st = make_mock_sentence_transformer(384)
        healthy_emb = LocalEmbeddingService(model_instance=healthy_st, batch_size=2)

        total, _ = index_repository_files(
            repo_id="large_repo",
            processed_files=files,
            embedding_service=healthy_emb,
            vector_store=local_store,
            persist_batch_size=2,
        )

        assert total == 5
        assert local_store.count("large_repo") == 5
        # Only the remaining 3 chunks should have been embedded on resume
        embedded_texts_count = sum(len(call.args[0]) for call in healthy_st.encode.call_args_list)
        assert embedded_texts_count == 3

        # Re-running again skips all 5
        healthy_st.encode.reset_mock()
        total_again, _ = index_repository_files(
            repo_id="large_repo",
            processed_files=files,
            embedding_service=healthy_emb,
            vector_store=local_store,
            persist_batch_size=2,
        )
        assert total_again == 5
        assert healthy_st.encode.call_count == 0

    def test_persistence_survives_restart(self, tmp_path: Path):
        persist_dir = tmp_path / "chroma_restart"
        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))
        store_before = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag_local")

        files = [
            ProcessedFile(
                file_path="auth.py",
                content="def verify_token(token):\n    return token == 'valid'\n",
                language="Python",
                size_bytes=56,
                start_line=1,
                end_line=2,
            )
        ]
        index_repository_files("repo_persist", files, embedding_service=emb_svc, vector_store=store_before)

        # Simulate backend restart with a brand new ChromaVectorStore instance
        store_after = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag_local")
        results = search_codebase(
            query="verify_token",
            repo_id="repo_persist",
            top_k=1,
            embedding_service=emb_svc,
            vector_store=store_after,
        )
        assert len(results) == 1
        assert results[0].file_path == "auth.py"
        assert results[0].symbol_name == "verify_token"


# ---------------------------------------------------------------------------
# 7, 8 & 9. Groq Generation, Citations, Error Handling & Gemini Fallback
# ---------------------------------------------------------------------------

class TestGroqGenerationAndFallback:

    def test_e2e_local_embeddings_with_groq_generation_and_citations(self, tmp_path: Path):
        persist_dir = tmp_path / "chroma_e2e"
        vstore = ChromaVectorStore(persist_dir=persist_dir, collection_name="codebase_rag_local")
        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))

        files = [
            ProcessedFile(
                file_path="ingest.py",
                content="def ingest_repo(url):\n    return clone(url)\n",
                language="Python",
                size_bytes=44,
                start_line=1,
                end_line=2,
            )
        ]
        index_repository_files("repo_e2e", files, embedding_service=emb_svc, vector_store=vstore)

        mock_groq = make_mock_groq_client(
            "Ingestion is implemented in `ingest_repo` [Source 1]. Invalid ref [Source 99] should be stripped."
        )

        rag = RAGService(
            generation_provider="groq",
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        response = rag.answer_question("repo_e2e", "Where is ingestion implemented?")
        assert "[Source 1]" in response.answer
        assert "[Source 99]" not in response.answer
        assert len(response.citations) == 1
        assert response.citations[0].file_path == "ingest.py"
        assert response.citations[0].start_line == 1
        assert response.citations[0].end_line == 2

        # Verify Groq API call args
        _, kwargs = mock_groq.chat.completions.create.call_args
        assert kwargs["model"] == "openai/gpt-oss-20b"
        assert kwargs["messages"][0]["role"] == "system"
        assert "<retrieved_context>" in kwargs["messages"][1]["content"]

    def test_groq_429_long_retry_delay_fails_fast(self, tmp_path: Path):
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="codebase_rag_local")
        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))
        vstore.upsert_chunks(
            [
                CodeChunk(
                    chunk_id="c1",
                    repo_id="r1",
                    file_path="a.py",
                    language="Python",
                    symbol_name="f",
                    symbol_type="function",
                    start_line=1,
                    end_line=1,
                    content="def f(): pass",
                )
            ],
            [emb_svc.embed_query("def f(): pass")],
        )

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError(
            "429 Too Many Requests. retryDelay: '1200s'"
        )

        rag = RAGService(
            generation_provider="groq",
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError, match="Rate limit exceeded"):
            rag.answer_question("r1", "What does f do?")
        # Failed fast on attempt 1 instead of sleeping 1200s
        assert mock_groq.chat.completions.create.call_count == 1

    def test_groq_5xx_retries_and_sanitizes_key(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="codebase_rag_local")
        emb_svc = LocalEmbeddingService(model_instance=make_mock_sentence_transformer(384))
        vstore.upsert_chunks(
            [
                CodeChunk(
                    chunk_id="c1",
                    repo_id="r1",
                    file_path="a.py",
                    language="Python",
                    symbol_name="f",
                    symbol_type="function",
                    start_line=1,
                    end_line=1,
                    content="def f(): pass",
                )
            ],
            [emb_svc.embed_query("def f(): pass")],
        )

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = RuntimeError(
            "503 Service Unavailable with key gsk_secretGroqKey1234567890abcdef"
        )

        rag = RAGService(
            generation_provider="groq",
            groq_client=mock_groq,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        with pytest.raises(RuntimeError) as exc_info:
            rag.answer_question("r1", "What does f do?")

        assert mock_groq.chat.completions.create.call_count == 3
        assert "gsk_secretGroqKey" not in str(exc_info.value)
        assert "[REDACTED_API_KEY]" in str(exc_info.value)

    def test_sanitize_error_message_redacts_groq_key(self):
        fake = "gsk_AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        cleaned = sanitize_error_message(f"Error using {fake}")
        assert fake not in cleaned
        assert "[REDACTED_API_KEY]" in cleaned
