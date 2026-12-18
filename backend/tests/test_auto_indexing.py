"""Automated tests for Phase 4.1 Automatic Indexing Integration.

Tests:
- API-triggered automatic indexing (POST /api/ingest).
- Successful end-to-end indexing response with all metadata fields.
- Gemini embedding failure handling (ingestion succeeds, indexing reported as failed).
- ChromaDB upsert failure handling and partial rollback.
- Preservation of auto_index=False behavior.
- Preservation of previous indexed data when re-indexing fails.
"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.schemas import IngestRequest, IngestionSummary, ProcessedFile
from app.services.embeddings import LocalEmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.ingestor import ingest_from_local_dir, ingest_repository
from app.routers.ingest import ingest_repo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_mock_embedding_service(dimension: int = 384, fail_with: Exception | None = None):
    """Create a mock LocalEmbeddingService."""
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dimension
    if fail_with:
        mock_st.encode.side_effect = fail_with
    else:
        def _encode(texts, **kwargs):
            return np.full((len(texts), dimension), 0.1, dtype=np.float32)
        mock_st.encode.side_effect = _encode
    return LocalEmbeddingService(model_instance=mock_st)


@pytest.fixture()
def mini_repo(tmp_path: Path) -> Path:
    """Create a minimal local repo for indexing tests."""
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "main.py").write_text("def run():\n    return 'running'\n", encoding="utf-8")
    (repo / "utils.py").write_text("def helper():\n    return 42\n", encoding="utf-8")
    return repo


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAutoIndexingIntegration:

    def test_auto_index_false_skips_indexing(self, mini_repo: Path):
        """Verify default auto_index=False keeps indexing_status='skipped'."""
        summary, files = ingest_from_local_dir(mini_repo, auto_index=False)
        assert summary.status == "completed"
        assert summary.ingestion_status == "completed"
        assert summary.indexing_status == "skipped"
        assert summary.total_chunks == 0
        assert summary.indexed_chunks == 0
        assert summary.indexing_error is None

    def test_auto_index_true_successful_indexing(self, mini_repo: Path, tmp_path: Path):
        """Verify auto_index=True generates chunks, embeddings, and stores in ChromaDB."""
        emb_svc = create_mock_embedding_service()
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        summary, files = ingest_from_local_dir(
            mini_repo,
            auto_index=True,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        assert summary.status == "completed"
        assert summary.ingestion_status == "completed"
        assert summary.indexing_status == "completed"
        assert summary.total_chunks == 2  # 2 functions in 2 files
        assert summary.indexed_chunks == 2
        assert summary.indexing_error is None
        assert vstore.count(summary.repo_id) == 2

    def test_embedding_failure_sets_indexing_failed_and_preserves_ingestion(
        self, mini_repo: Path, tmp_path: Path
    ):
        """Verify that when local embedding fails:
        - Ingestion is still reported as completed.
        - Indexing status is reported as failed with the error message.
        - Zero chunks are indexed.
        """
        emb_svc = create_mock_embedding_service(
            fail_with=RuntimeError("Local inference error: out of memory")
        )
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        summary, files = ingest_from_local_dir(
            mini_repo,
            auto_index=True,
            embedding_service=emb_svc,
            vector_store=vstore,
        )

        assert summary.status == "completed"
        assert summary.ingestion_status == "completed"
        assert summary.indexing_status == "failed"
        assert summary.indexed_chunks == 0
        assert summary.total_chunks == 2
        assert "Local inference error" in summary.indexing_error
        assert vstore.count(summary.repo_id) == 0

    def test_chromadb_failure_rolls_back_partial_data(self, mini_repo: Path):
        """Verify that when ChromaDB upsert fails, partial chunks are rolled back."""
        emb_svc = create_mock_embedding_service()
        mock_vstore = MagicMock()
        mock_vstore.upsert_chunks.side_effect = RuntimeError("Disk full / I/O error")

        summary, files = ingest_from_local_dir(
            mini_repo,
            auto_index=True,
            embedding_service=emb_svc,
            vector_store=mock_vstore,
        )

        assert summary.ingestion_status == "completed"
        assert summary.indexing_status == "failed"
        assert summary.indexed_chunks == 0
        assert "Disk full" in summary.indexing_error
        # Verify rollback was attempted
        mock_vstore.delete_repo.assert_called_once_with(summary.repo_id)

    def test_api_endpoint_invokes_auto_index(self, monkeypatch):
        """Verify POST /api/ingest schedules background ingestion with auto_index=True."""
        called_with = {}

        def mock_schedule(url, auto_index=False):
            called_with["url"] = url
            called_with["auto_index"] = auto_index
            return IngestionSummary(
                repo_id="mock_id_123",
                repo_url=url,
                status="queued",
                ingestion_status="queued",
                indexing_status="pending",
            )

        monkeypatch.setattr("app.routers.ingest.schedule_ingestion", mock_schedule)

        req = IngestRequest(repo_url="https://github.com/user/test-repo.git")
        result = ingest_repo(req)

        assert called_with["auto_index"] is True
        assert result.repo_id == "mock_id_123"
        assert result.status == "queued"
        assert result.indexing_status == "pending"

    def test_reindexing_failure_preserves_previous_valid_data(
        self, mini_repo: Path, tmp_path: Path
    ):
        """Verify that when a repository is re-ingested with a new repo_id,
        if the new indexing fails, the previous valid repository chunks remain intact.
        """
        emb_svc = create_mock_embedding_service()
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")

        # First ingestion succeeds
        s1, _ = ingest_from_local_dir(
            mini_repo, auto_index=True, embedding_service=emb_svc, vector_store=vstore
        )
        assert s1.indexing_status == "completed"
        assert vstore.count(s1.repo_id) == 2

        # Second ingestion with failing embedding
        fail_emb = create_mock_embedding_service(fail_with=RuntimeError("API Network Error"))
        s2, _ = ingest_from_local_dir(
            mini_repo, auto_index=True, embedding_service=fail_emb, vector_store=vstore
        )
        assert s2.indexing_status == "failed"
        assert s2.repo_id != s1.repo_id

        # Crucial check: Previous repository data under s1.repo_id is completely preserved!
        assert vstore.count(s1.repo_id) == 2
        # And failed new repo has 0 chunks
        assert vstore.count(s2.repo_id) == 0


class TestRealTimeIngestionProgress:
    """Tests for P5 background ingestion, monotonic progress tracking, and error states."""

    def test_background_ingestion_stages_and_monotonic_progress(self, mini_repo: Path, tmp_path: Path, monkeypatch):
        import time as _time
        from fastapi import HTTPException
        from app.routers.ingest import ingest_status
        from app.services import ingestor as ing_mod

        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_p5")
        emb_svc = create_mock_embedding_service()

        # Copy mini_repo into clone_dir when clone_repository is called
        def mock_clone(url, target_dir):
            import shutil
            shutil.copytree(mini_repo, target_dir)

        monkeypatch.setattr(ing_mod, "clone_repository", mock_clone)
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)

        observed_stages = []
        observed_pcts = []
        orig_update = ing_mod._update_job

        def spy_update(repo_id, **kwargs):
            orig_update(repo_id, **kwargs)
            snap = ing_mod.get_ingestion_status(repo_id)
            if snap:
                observed_stages.append(snap.current_stage)
                observed_pcts.append(snap.progress_percentage)

        monkeypatch.setattr(ing_mod, "_update_job", spy_update)

        scheduled = ingest_repo(IngestRequest(repo_url="https://github.com/test/mini_repo.git"))
        assert scheduled.status == "queued"

        # Poll until completed
        final = None
        for _ in range(50):
            final = ingest_status(scheduled.repo_id)
            if final.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert final is not None
        assert final.status == "completed"
        assert final.current_stage == "completed"
        assert final.progress_percentage == 100.0
        assert final.indexed_chunks == 2
        assert final.total_chunks == 2
        assert final.summary is not None
        assert final.summary.indexing_status == "completed"

        # Verify monotonic percentages & expected stages
        assert all(0.0 <= p <= 100.0 for p in observed_pcts)
        assert observed_pcts == sorted(observed_pcts)
        for expected_stage in ("cloning", "scanning", "parsing", "embedding", "indexing", "completed"):
            assert expected_stage in observed_stages

        # Unknown job raises 404
        with pytest.raises(HTTPException) as exc_info:
            ingest_status("nonexistent_id")
        assert exc_info.value.status_code == 404

    def test_git_clone_failure_marks_job_failed(self, monkeypatch):
        import time as _time
        from app.routers.ingest import ingest_status
        from app.services import ingestor as ing_mod

        def fail_clone(url, target_dir):
            raise RuntimeError("fatal: repository not found")

        monkeypatch.setattr(ing_mod, "clone_repository", fail_clone)

        scheduled = ingest_repo(IngestRequest(repo_url="https://github.com/test/bad_clone_repo.git"))
        final = None
        for _ in range(50):
            final = ingest_status(scheduled.repo_id)
            if final.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert final is not None
        assert final.status == "failed"
        assert final.current_stage == "failed"
        assert final.progress_percentage < 100.0
        assert "repository not found" in (final.error_message or "")

    def test_embedding_and_chromadb_failures_mark_job_failed(self, mini_repo: Path, tmp_path: Path, monkeypatch):
        import time as _time
        import shutil
        from app.routers.ingest import ingest_status
        from app.services import ingestor as ing_mod

        def mock_clone(url, target_dir):
            shutil.copytree(mini_repo, target_dir)

        monkeypatch.setattr(ing_mod, "clone_repository", mock_clone)

        # Case 1: Embedding failure
        fail_emb = create_mock_embedding_service(fail_with=RuntimeError("OOM during embed"))
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_fail")
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: fail_emb)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

        s1 = ingest_repo(IngestRequest(repo_url="https://github.com/test/fail_embed.git"))
        for _ in range(50):
            st1 = ingest_status(s1.repo_id)
            if st1.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert st1.status == "failed"
        assert st1.current_stage == "failed"
        assert "OOM during embed" in (st1.error_message or "")

        # Case 2: ChromaDB failure
        good_emb = create_mock_embedding_service()
        bad_vstore = MagicMock()
        bad_vstore.collection_name = "test_fail"
        bad_vstore.get_existing_chunk_ids.return_value = set()
        bad_vstore.upsert_chunks.side_effect = RuntimeError("ChromaDB write error")
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: good_emb)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: bad_vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: bad_vstore)

        s2 = ingest_repo(IngestRequest(repo_url="https://github.com/test/fail_chroma.git"))
        for _ in range(50):
            st2 = ingest_status(s2.repo_id)
            if st2.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert st2.status == "failed"
        assert st2.current_stage == "failed"
        assert "ChromaDB write error" in (st2.error_message or "")

    def test_duplicate_concurrent_ingestion_rejected_with_409(self, monkeypatch):
        import threading
        from fastapi import HTTPException
        from app.services import ingestor as ing_mod

        gate = threading.Event()

        def slow_clone(url, target_dir):
            gate.wait(timeout=2.0)
            raise RuntimeError("cancelled")

        monkeypatch.setattr(ing_mod, "clone_repository", slow_clone)

        url = "https://github.com/test/concurrent_repo.git"
        first = ingest_repo(IngestRequest(repo_url=url))
        assert first.status == "queued"

        try:
            with pytest.raises(HTTPException) as exc_info:
                ingest_repo(IngestRequest(repo_url=url))
            assert exc_info.value.status_code == 409
            assert "already in progress" in exc_info.value.detail
        finally:
            gate.set()

    def test_scheduling_failure_raises_http_500(self, monkeypatch):
        from fastapi import HTTPException
        from app.services import ingestor as ing_mod

        monkeypatch.setattr(
            ing_mod._ingest_executor,
            "submit",
            MagicMock(side_effect=RuntimeError("Executor shut down")),
        )

        with pytest.raises(HTTPException) as exc_info:
            ingest_repo(IngestRequest(repo_url="https://github.com/test/sched_fail.git"))
        assert exc_info.value.status_code == 500
        assert "Failed to schedule" in exc_info.value.detail

    def test_auto_index_releases_raw_files_and_bounds_stores(self, mini_repo: Path, tmp_path: Path, monkeypatch):
        """Verify raw ProcessedFile contents are released from _ingestion_store after auto_index=True."""
        import shutil
        from app.services import ingestor as ing_mod

        ing_mod._ingestion_store.clear()
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_mem", collection_name="test_mem")
        emb_svc = create_mock_embedding_service()

        monkeypatch.setattr(ing_mod, "clone_repository", lambda url, target_dir: shutil.copytree(mini_repo, target_dir))
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)

        summary = ingest_repository("https://github.com/test/mem_repo.git", auto_index=True)
        assert summary.indexing_status == "completed"
        stored = ing_mod.get_ingestion(summary.repo_id)
        assert stored is not None
        stored_summary, stored_files = stored
        assert stored_summary.repo_id == summary.repo_id
        assert stored_files == []

