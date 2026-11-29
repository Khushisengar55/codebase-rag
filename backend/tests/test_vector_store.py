"""Automated tests for Embeddings & ChromaDB Storage (Phase 4).

Tests:
- Mocked embedding generation and batch processing.
- Empty input and API error handling.
- ChromaDB vector store persistence in temporary directories.
- Batch upsert and duplicate chunk handling.
- Metadata preservation (symbol_name, symbol_type, lines, language).
- Repository-level isolation.
- Repository deletion without affecting other repositories.
- Semantic retrieval and top_k ranking.
- Empty collection and missing repository behavior.
- End-to-end pipeline integration.
"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.schemas import CodeChunk, ProcessedFile, RetrievedChunk
from app.services.embeddings import LocalEmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.pipeline import index_repository_files, search_codebase


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------

def make_mock_st(dimension: int = 384):
    """Create a mock SentenceTransformer that returns deterministic pseudo-embeddings."""
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dimension

    def _encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True):
        vectors = []
        for text in texts:
            val = float(sum(ord(c) for c in text) % 100) / 100.0
            vec = [val] * dimension
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)

    mock_st.encode.side_effect = _encode
    return mock_st


def make_sample_chunk(
    repo_id: str,
    file_path: str,
    content: str,
    symbol_name: str | None = "test_func",
    start_line: int = 1,
    end_line: int = 5,
    idx: int = 0,
) -> CodeChunk:
    """Create a sample CodeChunk for testing."""
    return CodeChunk(
        chunk_id=f"{repo_id}_{file_path}_{start_line}_{idx}",
        repo_id=repo_id,
        file_path=file_path,
        language="Python",
        symbol_name=symbol_name,
        symbol_type="function",
        start_line=start_line,
        end_line=end_line,
        content=content,
    )


# ---------------------------------------------------------------------------
# Test Embedding Service (Mocked)
# ---------------------------------------------------------------------------

class TestEmbeddingService:

    def test_embed_single_text(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st(dimension=8))
        vec = svc.embed_text("def hello(): pass")
        assert len(vec) == 8
        assert all(isinstance(v, float) for v in vec)

    def test_embed_empty_text_returns_empty_list(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st())
        assert svc.embed_text("") == []
        assert svc.embed_text("   \n\t  ") == []

    def test_embed_query(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st(dimension=6))
        vec = svc.embed_query("how does authentication work?")
        assert len(vec) == 6

    def test_embed_empty_query_raises_value_error(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st())
        with pytest.raises(ValueError, match="Query string cannot be empty"):
            svc.embed_query("")

    def test_batch_embedding(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st(dimension=4))
        texts = [f"def func_{i}(): return {i}" for i in range(10)]
        embeddings = svc.embed_texts(texts, batch_size=3)
        assert len(embeddings) == 10
        assert all(len(e) == 4 for e in embeddings)

    def test_embed_chunks(self):
        svc = LocalEmbeddingService(model_instance=make_mock_st(dimension=4))
        chunks = [
            make_sample_chunk("r1", "a.py", "x = 1", idx=0),
            make_sample_chunk("r1", "b.py", "y = 2", idx=1),
        ]
        embeddings = svc.embed_chunks(chunks)
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 4

    def test_model_failure_raises_error(self):
        mock_st = MagicMock()
        mock_st.encode.side_effect = RuntimeError("Model inference error")
        svc = LocalEmbeddingService(model_instance=mock_st)
        with pytest.raises(RuntimeError, match="Model inference error"):
            svc.embed_text("sample code")


# ---------------------------------------------------------------------------
# Test ChromaDB Vector Store
# ---------------------------------------------------------------------------

class TestChromaVectorStore:

    def test_init_and_count_empty(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        assert store.count() == 0
        assert store.count("non_existent_repo") == 0

    def test_upsert_and_count(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        chunks = [
            make_sample_chunk("repo_A", "math.py", "def add(a, b): return a + b", idx=0),
            make_sample_chunk("repo_A", "math.py", "def sub(a, b): return a - b", idx=1),
        ]
        embeddings = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
        count = store.upsert_chunks(chunks, embeddings)
        assert count == 2
        assert store.count() == 2
        assert store.count("repo_A") == 2

    def test_upsert_mismatch_raises_value_error(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        chunks = [make_sample_chunk("repo_A", "a.py", "x = 1")]
        with pytest.raises(ValueError, match="Mismatch"):
            store.upsert_chunks(chunks, [])

    def test_upsert_duplicate_chunk_id_updates(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        c1 = make_sample_chunk("repo_A", "a.py", "content v1", idx=0)
        c2 = make_sample_chunk("repo_A", "a.py", "content v2 updated", idx=0)  # same chunk_id
        store.upsert_chunks([c1], [[0.1, 0.2, 0.3, 0.4]])
        assert store.count("repo_A") == 1

        store.upsert_chunks([c2], [[0.9, 0.9, 0.9, 0.9]])
        assert store.count("repo_A") == 1

        stored = store.get_repo_chunks("repo_A")
        assert len(stored) == 1
        assert stored[0].content == "content v2 updated"

    def test_metadata_preservation(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        chunk = CodeChunk(
            chunk_id="test_meta_1",
            repo_id="repo_meta",
            file_path="src/service/auth.py",
            language="Python",
            symbol_name=None,  # test None sanitization
            symbol_type="block",
            start_line=15,
            end_line=42,
            content="TOKEN = 'xyz'",
        )
        store.upsert_chunks([chunk], [[0.1, 0.1, 0.1, 0.1]])
        retrieved = store.get_repo_chunks("repo_meta")
        assert len(retrieved) == 1
        r = retrieved[0]
        assert r.chunk_id == "test_meta_1"
        assert r.repo_id == "repo_meta"
        assert r.file_path == "src/service/auth.py"
        assert r.language == "Python"
        assert r.symbol_name is None  # sanitized from empty string
        assert r.symbol_type == "block"
        assert r.start_line == 15
        assert r.end_line == 42
        assert r.content == "TOKEN = 'xyz'"


# ---------------------------------------------------------------------------
# Test Repository Isolation & Deletion
# ---------------------------------------------------------------------------

class TestRepositoryIsolationAndDeletion:

    def test_repository_isolation(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        # Ingest Repo A
        chunks_a = [
            make_sample_chunk("repo_A", "a1.py", "python code A1", idx=0),
            make_sample_chunk("repo_A", "a2.py", "python code A2", idx=1),
        ]
        # Ingest Repo B
        chunks_b = [
            make_sample_chunk("repo_B", "b1.py", "typescript code B1", idx=0),
            make_sample_chunk("repo_B", "b2.py", "typescript code B2", idx=1),
        ]

        store.upsert_chunks(chunks_a, [[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]])
        store.upsert_chunks(chunks_b, [[0.8, 0.8, 0.8, 0.8], [0.9, 0.9, 0.9, 0.9]])

        assert store.count() == 4
        assert store.count("repo_A") == 2
        assert store.count("repo_B") == 2

        # Query repo_A returns ONLY repo_A chunks
        results_a = store.query([0.15, 0.15, 0.15, 0.15], repo_id="repo_A", top_k=5)
        assert len(results_a) == 2
        assert all(r.repo_id == "repo_A" for r in results_a)
        assert all("code A" in r.content for r in results_a)

        # Query repo_B returns ONLY repo_B chunks
        results_b = store.query([0.85, 0.85, 0.85, 0.85], repo_id="repo_B", top_k=5)
        assert len(results_b) == 2
        assert all(r.repo_id == "repo_B" for r in results_b)
        assert all("code B" in r.content for r in results_b)

        # Query unknown repo returns empty list
        results_c = store.query([0.1, 0.1, 0.1, 0.1], repo_id="unknown_repo", top_k=5)
        assert results_c == []

    def test_repository_specific_deletion(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        chunks_a = [make_sample_chunk("repo_A", "a.py", "code A", idx=0)]
        chunks_b = [make_sample_chunk("repo_B", "b.py", "code B", idx=0)]

        store.upsert_chunks(chunks_a, [[0.1, 0.2, 0.3, 0.4]])
        store.upsert_chunks(chunks_b, [[0.5, 0.6, 0.7, 0.8]])

        # Delete repo_A
        deleted = store.delete_repo("repo_A")
        assert deleted == 1

        # Repo A is gone
        assert store.count("repo_A") == 0
        assert store.query([0.1, 0.2, 0.3, 0.4], repo_id="repo_A") == []

        # Repo B is intact
        assert store.count("repo_B") == 1
        assert len(store.query([0.5, 0.6, 0.7, 0.8], repo_id="repo_B")) == 1


# ---------------------------------------------------------------------------
# Test Semantic Retrieval Ranking
# ---------------------------------------------------------------------------

class TestSemanticRetrieval:

    def test_top_k_ranking_and_distances(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        # Create 5 chunks with distinct embeddings
        chunks = [
            make_sample_chunk("repo_R", f"file_{i}.py", f"content {i}", idx=i)
            for i in range(5)
        ]
        # Vectors with varying distances to query [0.0, 0.0, 0.0, 0.0]
        embs = [
            [0.1, 0.0, 0.0, 0.0],  # closest
            [0.3, 0.0, 0.0, 0.0],  # second closest
            [0.5, 0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],  # farthest
        ]
        store.upsert_chunks(chunks, embs)

        # Query top 2
        results = store.query([0.0, 0.0, 0.0, 0.0], repo_id="repo_R", top_k=2)
        assert len(results) == 2
        # Verify first is closest
        assert results[0].content == "content 0"
        assert results[1].content == "content 1"
        assert results[0].distance is not None
        assert results[0].distance <= results[1].distance

    def test_empty_query_embedding_returns_empty(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        assert store.query([], repo_id="repo_R") == []


# ---------------------------------------------------------------------------
# Test Pipeline Integration
# ---------------------------------------------------------------------------

class TestPipelineIntegration:

    def test_index_and_search_pipeline(self, tmp_path: Path):
        emb_svc = LocalEmbeddingService(model_instance=make_mock_st(dimension=4))
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        processed = [
            ProcessedFile(
                file_path="math.py",
                content="def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return a * b\n",
                language="Python",
                size_bytes=60,
                start_line=1,
                end_line=5,
            ),
            ProcessedFile(
                file_path="README.md",
                content="# Calculator Library\nSimple arithmetic helpers.\n",
                language="Markdown",
                size_bytes=50,
                start_line=1,
                end_line=2,
            ),
        ]

        # 1. Index
        count, chunks = index_repository_files(
            repo_id="calc_repo",
            processed_files=processed,
            embedding_service=emb_svc,
            vector_store=store,
        )
        assert count > 0
        assert len(chunks) == count
        assert store.count("calc_repo") == count

        # 2. Search
        retrieved = search_codebase(
            query="arithmetic operations",
            repo_id="calc_repo",
            top_k=3,
            embedding_service=emb_svc,
            vector_store=store,
        )
        assert len(retrieved) > 0
        assert all(r.repo_id == "calc_repo" for r in retrieved)
        assert all(r.content is not None for r in retrieved)
        assert all(r.start_line >= 1 for r in retrieved)

    def test_search_empty_query_returns_empty(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
        assert search_codebase("", "repo_123", vector_store=store) == []
        assert search_codebase("   ", "repo_123", vector_store=store) == []
