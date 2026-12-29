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
from app.services.vector_store import ChromaVectorStore, DEFAULT_DELETE_BATCH_SIZE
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

    def test_large_repository_deletion_preserves_other_repos(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma_large", collection_name="test_large_col")

        large_count = 2500
        large_chunks = [
            make_sample_chunk(
                "large_repo",
                f"pkg/mod_{i // 100}.py",
                f"def fn_{i}(): return {i}",
                symbol_name=f"fn_{i}",
                start_line=(i % 100) + 1,
                end_line=(i % 100) + 2,
                idx=i,
            )
            for i in range(large_count)
        ]
        large_embs = [[0.1, 0.2, 0.3, 0.4] for _ in range(large_count)]

        intact_count = 25
        intact_chunks = [
            make_sample_chunk("intact_repo", f"keep_{i}.py", f"def keep_{i}(): pass", idx=i)
            for i in range(intact_count)
        ]
        intact_embs = [[0.8, 0.7, 0.6, 0.5] for _ in range(intact_count)]

        store.upsert_chunks(large_chunks, large_embs)
        store.upsert_chunks(intact_chunks, intact_embs)

        assert store.count("large_repo") == large_count
        assert store.count("intact_repo") == intact_count

        deleted = store.delete_repo("large_repo")

        assert deleted == large_count
        assert store.count("large_repo") == 0
        assert store.get_existing_chunk_ids("large_repo") == set()
        assert store.query([0.1, 0.2, 0.3, 0.4], repo_id="large_repo") == []
        assert store.count("intact_repo") == intact_count
        intact_hits = store.query([0.8, 0.7, 0.6, 0.5], repo_id="intact_repo", top_k=5)
        assert len(intact_hits) == 5
        assert all(hit.repo_id == "intact_repo" for hit in intact_hits)

    def test_large_repository_deletion_bounded_batch_fallback_and_adaptive_split(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma_batch", collection_name="test_batch_col")

        target_count = 1200
        target_chunks = [
            make_sample_chunk("batch_repo", f"f_{i}.py", f"x = {i}", idx=i)
            for i in range(target_count)
        ]
        other_chunks = [
            make_sample_chunk("other_repo", f"o_{i}.py", f"y = {i}", idx=i)
            for i in range(10)
        ]

        store.upsert_chunks(target_chunks, [[0.2, 0.2, 0.2, 0.2] for _ in target_chunks])
        store.upsert_chunks(other_chunks, [[0.9, 0.9, 0.9, 0.9] for _ in other_chunks])

        real_delete = store._collection.delete
        observed_id_batches: list[int] = []

        def _guarded_delete(*, ids=None, where=None, where_document=None, limit=None):
            if where is not None:
                raise RuntimeError("Execution failed on sql: too many SQL variables")
            if ids is not None:
                assert len(ids) <= DEFAULT_DELETE_BATCH_SIZE
                observed_id_batches.append(len(ids))
                if len(ids) > 200:
                    raise RuntimeError("too many SQL variables")
            return real_delete(ids=ids, where=where, where_document=where_document, limit=limit)

        monkeypatch.setattr(store._collection, "delete", _guarded_delete)

        deleted = store.delete_repo("batch_repo")

        assert deleted == target_count
        assert observed_id_batches
        assert max(observed_id_batches) <= DEFAULT_DELETE_BATCH_SIZE
        assert any(size <= 200 for size in observed_id_batches)
        assert store.count("batch_repo") == 0
        assert store.count("other_repo") == 10

    def test_delete_missing_repo_returns_zero_without_affecting_other_repos(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma_missing", collection_name="test_missing_col")

        # Empty collection case
        assert store.delete_repo("missing_repo") == 0

        chunks = [make_sample_chunk("existing_repo", "app.py", "print(1)", idx=0)]
        store.upsert_chunks(chunks, [[0.1, 0.2, 0.3, 0.4]])

        # Non-empty collection, missing repo_id
        assert store.delete_repo("missing_repo") == 0
        assert store.count("existing_repo") == 1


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


class TestHybridSearch:
    """Tests for BM25, RRF, exact-match boosting, LRU cache, and compatibility."""

    @staticmethod
    def _chunk(
        chunk_id: str,
        repo_id: str,
        file_path: str,
        content: str,
        symbol_name: str | None = None,
        symbol_type: str = "function",
        distance: float | None = 0.5,
    ):
        from app.schemas import RetrievedChunk

        return RetrievedChunk(
            chunk_id=chunk_id,
            repo_id=repo_id,
            file_path=file_path,
            language="Python",
            symbol_name=symbol_name,
            symbol_type=symbol_type,
            start_line=1,
            end_line=10,
            content=content,
            distance=distance,
        )

    def test_tokenizer_preserves_snake_and_camel_case(self):
        from app.services.pipeline import tokenize_code

        snake_tokens = tokenize_code("def fetch_user_profile_by_id(): pass")
        assert "fetch_user_profile_by_id" in snake_tokens
        assert "fetch" in snake_tokens
        assert "profile" in snake_tokens

        camel_tokens = tokenize_code("class LocalEmbeddingService: def getUserById(): pass")
        assert "localembeddingservice" in camel_tokens
        assert "local" in camel_tokens
        assert "embedding" in camel_tokens
        assert "service" in camel_tokens
        assert "getuserbyid" in camel_tokens
        assert "user" in camel_tokens

    def test_bm25_accuracy_and_identifier_matching(self):
        from app.services.pipeline import BM25Index

        c1 = self._chunk("c1", "r1", "auth/users.py", "def get_user_by_id(uid): return db[uid]", "get_user_by_id")
        c2 = self._chunk("c2", "r1", "ml/knn.py", "class KNeighborsClassifier:\n    def fit(self, X, y): pass", "KNeighborsClassifier", "class")
        c3 = self._chunk("c3", "r1", "utils/text.py", "def normalizeTextBuffer(s): return s.strip()", "normalizeTextBuffer")

        index = BM25Index([c1, c2, c3])
        assert index.search("get_user_by_id", top_k=2)[0].chunk_id == "c1"
        assert index.search("KNeighborsClassifier", top_k=2)[0].chunk_id == "c2"
        assert index.search("normalizeTextBuffer", top_k=2)[0].chunk_id == "c3"
        assert index.search("auth/users.py", top_k=2)[0].chunk_id == "c1"

    def test_rrf_deduplication_and_exact_symbol_boost(self):
        from app.services.pipeline import reciprocal_rank_fusion

        c_exact = self._chunk("c1", "r1", "ml/knn.py", "class KNN:\n    pass", symbol_name="KNN", symbol_type="class", distance=0.45)
        c_other = self._chunk("c2", "r1", "ml/train.py", "def train_model(): pass", symbol_name="train_model", distance=0.20)
        c_dup = self._chunk("c1", "r1", "ml/knn.py", "class KNN:\n    pass", symbol_name="KNN", symbol_type="class", distance=None)

        fused = reciprocal_rank_fusion(
            dense_results=[c_other, c_exact],
            bm25_results=[c_dup, c_other],
            query="Where is KNN implemented?",
            top_k=5,
            rrf_k=60,
        )
        assert [c.chunk_id for c in fused] == ["c1", "c2"]

    def test_hybrid_search_repo_isolation_and_empty_repo(self):
        from app.services.pipeline import clear_bm25_cache

        clear_bm25_cache()

        class FakeEmbedder:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2, 0.3]

        class FakeStore:
            collection_name = "fake_col"

            def __init__(self):
                self.data = {
                    "repo_a": [self._chunk("a1", "repo_a", "a.py", "def alpha_func(): pass", "alpha_func", distance=0.1)],
                    "repo_b": [self._chunk("b1", "repo_b", "b.py", "def alpha_func(): pass", "alpha_func", distance=0.1)],
                    "empty_repo": [],
                }

            _chunk = staticmethod(TestHybridSearch._chunk)

            def count(self, repo_id: str | None = None) -> int:
                return len(self.data.get(repo_id or "", []))

            def query(self, query_embedding, repo_id: str, top_k: int = 5):
                return self.data.get(repo_id, [])[:top_k]

            def get_repo_chunks(self, repo_id: str):
                return self.data.get(repo_id, [])

        store = FakeStore()
        emb = FakeEmbedder()

        res_a = search_codebase("alpha_func", "repo_a", top_k=5, embedding_service=emb, vector_store=store)
        assert len(res_a) == 1
        assert all(r.repo_id == "repo_a" for r in res_a)

        res_empty = search_codebase("alpha_func", "empty_repo", top_k=5, embedding_service=emb, vector_store=store)
        assert res_empty == []

    def test_bm25_lru_cache_eviction_max_3(self):
        from app.services.pipeline import clear_bm25_cache, get_bm25_cache_keys

        clear_bm25_cache()

        class FakeEmbedder:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2]

        class FakeStore:
            collection_name = "cache_col"

            def count(self, repo_id: str | None = None) -> int:
                return 1

            def query(self, query_embedding, repo_id: str, top_k: int = 5):
                return [TestHybridSearch._chunk(f"{repo_id}_1", repo_id, "m.py", "def fn(): pass", "fn")]

            def get_repo_chunks(self, repo_id: str):
                return [TestHybridSearch._chunk(f"{repo_id}_1", repo_id, "m.py", "def fn(): pass", "fn")]

        store = FakeStore()
        emb = FakeEmbedder()

        for rid in ("r1", "r2", "r3"):
            search_codebase("fn", rid, embedding_service=emb, vector_store=store)
        assert get_bm25_cache_keys() == ["cache_col:r1", "cache_col:r2", "cache_col:r3"]

        # Touch r1 so r2 becomes LRU, then insert r4 -> r2 should be evicted
        search_codebase("fn", "r1", embedding_service=emb, vector_store=store)
        search_codebase("fn", "r4", embedding_service=emb, vector_store=store)
        keys = get_bm25_cache_keys()
        assert len(keys) == 3
        assert "cache_col:r2" not in keys
        assert keys == ["cache_col:r3", "cache_col:r1", "cache_col:r4"]

    def test_semantic_mode_and_chat_request_backward_compatibility(self, monkeypatch, create_test_user):
        from unittest.mock import MagicMock
        from app.routers.chat import chat_endpoint
        from app.schemas import ChatRequest, ChatResponse

        user, _, _ = create_test_user(owned_repos=["r1"])

        class FakeEmbedder:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2]

        class FakeStore:
            collection_name = "compat_col"

            def __init__(self):
                self.get_repo_chunks_called = False

            def query(self, query_embedding, repo_id: str, top_k: int = 5):
                return [TestHybridSearch._chunk("s1", repo_id, "s.py", "def sem(): pass", "sem")]

            def get_repo_chunks(self, repo_id: str):
                self.get_repo_chunks_called = True
                return []

        store = FakeStore()
        res = search_codebase(
            "sem",
            "r1",
            top_k=5,
            embedding_service=FakeEmbedder(),
            vector_store=store,
            search_mode="semantic",
        )
        assert len(res) == 1
        assert store.get_repo_chunks_called is False

        # Verify ChatRequest works without search_mode (backward compatible) and with search_mode
        req_legacy = ChatRequest(repo_id="r1", question="What is sem?")
        assert req_legacy.search_mode is None

        mock_rag = MagicMock()
        mock_rag.answer_question.return_value = ChatResponse(
            answer="ok", citations=[], retrieved_chunks_count=1, repo_id="r1"
        )
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        out1 = chat_endpoint(req_legacy, current_user=user)
        assert out1.answer == "ok"

        req_hybrid = ChatRequest(repo_id="r1", question="What is sem?", search_mode="hybrid")
        out2 = chat_endpoint(req_hybrid, current_user=user)
        assert out2.answer == "ok"

    def test_same_count_content_update_invalidates_bm25_cache(self, tmp_path: Path):
        from app.schemas import CodeChunk
        from app.services.pipeline import clear_bm25_cache

        clear_bm25_cache()
        store = ChromaVectorStore(persist_dir=tmp_path / "chroma_inv", collection_name="inv_col")

        class DummyEmb:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2, 0.3]

        c_old = CodeChunk(
            chunk_id="same_id_1",
            repo_id="repo_upd",
            file_path="mod.py",
            language="Python",
            symbol_name="legacy_token_alpha",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def legacy_token_alpha(): return 1",
        )
        store.upsert_chunks([c_old], [[0.1, 0.2, 0.3]])
        emb = DummyEmb()

        res1 = search_codebase("legacy_token_alpha", "repo_upd", embedding_service=emb, vector_store=store)
        assert len(res1) == 1
        assert "legacy_token_alpha" in res1[0].content

        # Update content in-place with the exact same chunk count (1 chunk)
        c_new = CodeChunk(
            chunk_id="same_id_1",
            repo_id="repo_upd",
            file_path="mod.py",
            language="Python",
            symbol_name="refactored_token_beta",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def refactored_token_beta(): return 2",
        )
        store.upsert_chunks([c_new], [[0.1, 0.2, 0.3]])

        res2 = search_codebase("refactored_token_beta", "repo_upd", embedding_service=emb, vector_store=store)
        assert len(res2) == 1
        assert "refactored_token_beta" in res2[0].content

    def test_concurrent_uncached_queries_trigger_single_bm25_build(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from app.services.pipeline import clear_bm25_cache

        clear_bm25_cache()

        class CountingEmbedder:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2]

        class CountingStore:
            collection_name = "concurrent_col"

            def __init__(self):
                self.build_calls = 0
                self._lock = threading.Lock()

            def count(self, repo_id: str | None = None) -> int:
                return 1

            def query(self, query_embedding, repo_id: str, top_k: int = 5):
                return [TestHybridSearch._chunk("cc1", repo_id, "m.py", "def concurrent_fn(): pass", "concurrent_fn")]

            def get_repo_chunks(self, repo_id: str):
                with self._lock:
                    self.build_calls += 1
                time.sleep(0.05)
                return [TestHybridSearch._chunk("cc1", repo_id, "m.py", "def concurrent_fn(): pass", "concurrent_fn")]

        store = CountingStore()
        emb = CountingEmbedder()

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(
                pool.map(
                    lambda _: search_codebase("concurrent_fn", "repo_conc", embedding_service=emb, vector_store=store),
                    range(6),
                )
            )

        assert all(len(r) == 1 for r in results)
        assert store.build_calls == 1

    def test_short_symbol_names_do_not_get_false_positive_boost(self):
        from app.services.pipeline import _compute_exact_match_boost

        c_short = self._chunk("s1", "r1", "app/services/helper.py", "def id(): pass", symbol_name="id")
        c_fn = self._chunk("s2", "r1", "app/services/helper.py", "def fn(): pass", symbol_name="fn")
        c_exact = self._chunk("s3", "r1", "app/services/auth.py", "def identifier(): pass", symbol_name="identifier")

        # Querying "identifier" in "services" must NOT boost short symbol "id" or dir "services"
        assert _compute_exact_match_boost(c_short, ["identifier", "services"]) == 0.0
        assert _compute_exact_match_boost(c_fn, ["config_fn_helper", "app"]) == 0.0
        assert _compute_exact_match_boost(c_exact, ["identifier"]) == 0.025
        # Legitimate exact short symbol query still gets exact boost
        assert _compute_exact_match_boost(c_short, ["id"]) == 0.025

    def test_zero_bm25_hits_still_returns_dense_results(self):
        from app.services.pipeline import clear_bm25_cache

        clear_bm25_cache()

        class FakeEmbedder:
            def embed_query(self, q: str) -> list[float]:
                return [0.1, 0.2]

        class FakeStore:
            collection_name = "zero_bm25_col"

            def count(self, repo_id: str | None = None) -> int:
                return 1

            def query(self, query_embedding, repo_id: str, top_k: int = 5):
                return [TestHybridSearch._chunk("d1", repo_id, "auth.py", "def verify_jwt_token(): pass", "verify_jwt_token", distance=0.12)]

            def get_repo_chunks(self, repo_id: str):
                return [TestHybridSearch._chunk("d1", repo_id, "auth.py", "def verify_jwt_token(): pass", "verify_jwt_token")]

        # Query has zero lexical overlap with "verify_jwt_token"
        res = search_codebase(
            "authentication middleware",
            "r_zero",
            top_k=5,
            embedding_service=FakeEmbedder(),
            vector_store=FakeStore(),
        )
        assert len(res) == 1
        assert res[0].chunk_id == "d1"

    def test_invalid_search_mode_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported search_mode"):
            search_codebase("anything", "r1", search_mode="invalid_mode")


def test_vector_store_defaults_to_active_collection_name(tmp_path: Path, monkeypatch):
    """Ensure ChromaVectorStore uses settings.active_collection_name consistently."""
    from app.config import Settings

    custom_settings = Settings(
        chroma_collection_name="legacy_unused_col",
        local_chroma_collection_name="custom_active_col",
    )
    monkeypatch.setattr("app.services.vector_store.settings", custom_settings)
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma_default")
    assert store.collection_name == "custom_active_col"
