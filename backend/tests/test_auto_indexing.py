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
from app.routers.ingest import ingest_repo, ingest_status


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

    def test_api_endpoint_invokes_auto_index(self, monkeypatch, auth_user):
        """Verify POST /api/ingest schedules background ingestion with auto_index=True."""
        user, _, _ = auth_user
        called_with = {}

        def mock_schedule(url, auto_index=False, *, user_id=""):
            called_with["url"] = url
            called_with["auto_index"] = auto_index
            called_with["user_id"] = user_id
            return IngestionSummary(
                repo_id="mock_id_123",
                repo_url=url,
                status="queued",
                ingestion_status="queued",
                indexing_status="pending",
            )

        monkeypatch.setattr("app.routers.ingest.schedule_ingestion", mock_schedule)

        req = IngestRequest(repo_url="https://github.com/user/test-repo.git")
        result = ingest_repo(req, current_user=user)

        assert called_with["auto_index"] is True
        assert called_with["user_id"] == user.id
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

    def test_background_ingestion_stages_and_monotonic_progress(
        self, mini_repo: Path, tmp_path: Path, monkeypatch, auth_user
    ):
        import time as _time
        from fastapi import HTTPException
        from app.services import ingestor as ing_mod

        user, _, _ = auth_user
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

        scheduled = ingest_repo(
            IngestRequest(repo_url="https://github.com/test/mini_repo.git"),
            current_user=user,
        )
        assert scheduled.status == "queued"

        # Poll until completed
        final = None
        for _ in range(50):
            final = ingest_status(scheduled.repo_id, current_user=user)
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
            ingest_status("nonexistent_id", current_user=user)
        assert exc_info.value.status_code == 404

    def test_git_clone_failure_marks_job_failed(self, monkeypatch, auth_user):
        import time as _time
        from app.services import ingestor as ing_mod

        user, _, _ = auth_user

        def fail_clone(url, target_dir):
            raise RuntimeError("fatal: repository not found")

        monkeypatch.setattr(ing_mod, "clone_repository", fail_clone)

        scheduled = ingest_repo(
            IngestRequest(repo_url="https://github.com/test/bad_clone_repo.git"),
            current_user=user,
        )
        final = None
        for _ in range(50):
            final = ingest_status(scheduled.repo_id, current_user=user)
            if final.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert final is not None
        assert final.status == "failed"
        assert final.current_stage == "failed"
        assert final.progress_percentage < 100.0
        assert "repository not found" in (final.error_message or "")

    def test_embedding_and_chromadb_failures_mark_job_failed(
        self, mini_repo: Path, tmp_path: Path, monkeypatch, auth_user
    ):
        import time as _time
        import shutil
        from app.services import ingestor as ing_mod

        user, _, _ = auth_user

        def mock_clone(url, target_dir):
            shutil.copytree(mini_repo, target_dir)

        monkeypatch.setattr(ing_mod, "clone_repository", mock_clone)

        # Case 1: Embedding failure
        fail_emb = create_mock_embedding_service(fail_with=RuntimeError("OOM during embed"))
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_fail")
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: fail_emb)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

        s1 = ingest_repo(
            IngestRequest(repo_url="https://github.com/test/fail_embed.git"),
            current_user=user,
        )
        for _ in range(50):
            st1 = ingest_status(s1.repo_id, current_user=user)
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

        s2 = ingest_repo(
            IngestRequest(repo_url="https://github.com/test/fail_chroma.git"),
            current_user=user,
        )
        for _ in range(50):
            st2 = ingest_status(s2.repo_id, current_user=user)
            if st2.status in ("completed", "failed"):
                break
            _time.sleep(0.05)

        assert st2.status == "failed"
        assert st2.current_stage == "failed"
        assert "ChromaDB write error" in (st2.error_message or "")

    def test_duplicate_concurrent_ingestion_rejected_with_409(self, monkeypatch, auth_user):
        import threading
        import time as _time
        from fastapi import HTTPException
        from app.services import ingestor as ing_mod

        user, _, _ = auth_user
        gate = threading.Event()

        def slow_clone(url, target_dir):
            gate.wait(timeout=2.0)
            raise RuntimeError("cancelled")

        monkeypatch.setattr(ing_mod, "clone_repository", slow_clone)

        url = "https://github.com/test/concurrent_repo.git"
        first = ingest_repo(IngestRequest(repo_url=url), current_user=user)
        assert first.status == "queued"

        try:
            with pytest.raises(HTTPException) as exc_info:
                ingest_repo(IngestRequest(repo_url=url), current_user=user)
            assert exc_info.value.status_code == 409
            assert "already in progress" in exc_info.value.detail
        finally:
            gate.set()
            for _ in range(60):
                st = ing_mod.get_ingestion_status(first.repo_id)
                if st is not None and st.status in ("completed", "failed"):
                    break
                _time.sleep(0.05)

    def test_scheduling_failure_raises_http_500(self, monkeypatch, auth_user):
        from fastapi import HTTPException
        from app.services import ingestor as ing_mod

        user, _, _ = auth_user
        monkeypatch.setattr(
            ing_mod._ingest_executor,
            "submit",
            MagicMock(side_effect=RuntimeError("Executor shut down")),
        )

        with pytest.raises(HTTPException) as exc_info:
            ingest_repo(
                IngestRequest(repo_url="https://github.com/test/sched_fail.git"),
                current_user=user,
            )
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


class TestLocalFolderUploadIntegration:
    """End-to-end integration tests for POST /api/ingest/upload and staging isolation."""

    def test_upload_endpoint_stages_indexes_preserves_paths_and_cleans_temp(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import time
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services import ingestor as ing_mod
        from app.services.pipeline import search_codebase

        _, _, headers = auth_user
        ing_mod._ingestion_jobs.clear()
        ing_mod._ingestion_store.clear()

        staging_parent = tmp_path / "staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        vstore = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_upload", collection_name="test_upload"
        )
        emb_svc = create_mock_embedding_service()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

        client = TestClient(app)
        files_payload = [
            ("files", ("utils.py", b"def greet(name: str) -> str:\n    return f'hello {name}'\n", "text/x-python")),
            ("files", ("main.py", b"from src.utils import greet\n\nprint(greet('world'))\n", "text/x-python")),
            ("files", ("README.md", b"# Local Demo Project\nUses greet helper.\n", "text/markdown")),
            ("files", ("config", b"[core]\n", "text/plain")),
            ("files", ("index.js", b"export const ignored = 1;\n", "text/javascript")),
            ("files", (".env", b"GROQ_API_KEY=gsk_super_secret\n", "text/plain")),
            ("files", ("archive.zip", b"PK\x03\x04not_extracted", "application/zip")),
        ]
        form_data = {
            "folder_name": "My Sample App",
            "relative_paths": [
                "src/utils.py",
                "backend/main.py",
                "README.md",
                ".git/config",
                "node_modules/pkg/index.js",
                ".env",
                "archive.zip",
            ],
        }

        resp = client.post("/api/ingest/upload", files=files_payload, data=form_data, headers=headers)
        assert resp.status_code == 200
        queued = resp.json()
        repo_id = queued["repo_id"]
        assert len(repo_id) == 12
        assert queued["repo_url"] == "local://My-Sample-App"
        assert queued["status"] == "queued"

        final_status = None
        for _ in range(80):
            sresp = client.get(f"/api/ingest/{repo_id}/status", headers=headers)
            assert sresp.status_code == 200
            final_status = sresp.json()
            if final_status["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "completed"
        assert final_status["current_stage"] == "completed"
        assert final_status["progress_percentage"] == 100.0
        summary = final_status["summary"]
        assert summary["files_processed"] == 3
        assert summary["ignored_files"] == 4
        assert summary["indexed_chunks"] == summary["total_chunks"] > 0

        stored_chunks = vstore.get_repo_chunks(repo_id)
        stored_paths = {chunk.file_path for chunk in stored_chunks}
        assert stored_paths == {"src/utils.py", "backend/main.py", "README.md"}
        assert all(chunk.start_line >= 1 for chunk in stored_chunks)

        hits = search_codebase(
            query="Where is greet defined?",
            repo_id=repo_id,
            top_k=3,
            embedding_service=emb_svc,
            vector_store=vstore,
            search_mode="hybrid",
        )
        assert any(hit.file_path == "src/utils.py" for hit in hits)
        assert list(staging_parent.iterdir()) == []

    def test_validate_uploaded_relative_path_rejects_malicious_inputs(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services import ingestor as ing_mod

        _, _, headers = auth_user
        malicious_paths = [
            "",
            "   ",
            "../secret.py",
            "src/../../etc/passwd",
            "/etc/passwd",
            "\\Windows\\System32\\cmd.exe",
            "C:\\Users\\demo\\a.py",
            "D:/repo/a.py",
            "file:///etc/passwd",
            "src/\x00evil.py",
            "src/bad\nline.py",
            "shortcut.lnk",
            "nested/target.symlink",
            "site.url",
            "src/",
        ]
        for bad in malicious_paths:
            with pytest.raises(ValueError):
                ing_mod.validate_uploaded_relative_path(bad)

        staging_parent = tmp_path / "bad_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        client = TestClient(app)
        bad_resp = client.post(
            "/api/ingest/upload",
            files=[("files", ("evil.py", b"print(1)\n", "text/x-python"))],
            data={"relative_paths": ["../evil.py"]},
            headers=headers,
        )
        assert bad_resp.status_code == 400
        assert "traversal" in bad_resp.json()["detail"].lower()

        mismatch_resp = client.post(
            "/api/ingest/upload",
            files=[("files", ("a.py", b"x = 1\n", "text/x-python"))],
            data={"relative_paths": ["a.py", "b.py"]},
            headers=headers,
        )
        assert mismatch_resp.status_code == 400
        assert "mismatch" in mismatch_resp.json()["detail"].lower()
        assert list(staging_parent.iterdir()) == []

    def test_stage_uploaded_directory_enforces_limits_and_rejects_archives_only(
        self, tmp_path: Path, monkeypatch
    ):
        from app.services import ingestor as ing_mod

        staging_parent = tmp_path / "limit_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        with pytest.raises(ValueError, match="exceeds maximum allowed limit"):
            ing_mod.stage_uploaded_directory(
                [("a.py", b"x = 1\n" * 10)],
                max_repo_disk_bytes=16,
                max_files=10,
            )

        with pytest.raises(ValueError, match="file limit"):
            ing_mod.stage_uploaded_directory(
                [("a.py", b"x = 1\n"), ("b.py", b"y = 2\n")],
                max_repo_disk_bytes=10_000,
                max_files=1,
            )

        with pytest.raises(ValueError, match="No supported source code files"):
            ing_mod.stage_uploaded_directory(
                [("repo.zip", b"PK\x03\x04"), (".env", b"KEY=val")],
                max_repo_disk_bytes=10_000,
                max_files=10,
            )

        with pytest.raises(ValueError, match="Duplicate relative file path"):
            ing_mod.stage_uploaded_directory(
                [("src/a.py", b"x = 1\n"), ("src\\a.py", b"x = 2\n")],
                max_repo_disk_bytes=10_000,
                max_files=10,
            )

        assert list(staging_parent.iterdir()) == []

    def test_upload_cleans_staging_dir_and_marks_failed_on_indexing_error(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import time
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services import ingestor as ing_mod

        _, _, headers = auth_user
        ing_mod._ingestion_jobs.clear()
        ing_mod._ingestion_store.clear()

        staging_parent = tmp_path / "fail_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        failing_vstore = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_fail", collection_name="test_upload_fail"
        )
        monkeypatch.setattr(
            failing_vstore,
            "upsert_chunks",
            lambda chunks, embeddings, **kw: (_ for _ in ()).throw(
                RuntimeError("simulated chroma write failure")
            ),
        )
        emb_svc = create_mock_embedding_service()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: failing_vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: failing_vstore)

        client = TestClient(app)
        resp = client.post(
            "/api/ingest/upload",
            files=[("files", ("app.py", b"def run():\n    return 42\n", "text/x-python"))],
            data={"folder_name": "Broken App", "relative_paths": ["app.py"]},
            headers=headers,
        )
        assert resp.status_code == 200
        repo_id = resp.json()["repo_id"]

        final_status = None
        for _ in range(80):
            sresp = client.get(f"/api/ingest/{repo_id}/status", headers=headers)
            final_status = sresp.json()
            if final_status["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "failed"
        assert final_status["indexed_chunks"] == 0
        assert "simulated chroma write failure" in (final_status["error_message"] or "")
        assert list(staging_parent.iterdir()) == []

    def test_upload_capacity_limit_unique_ids_and_github_ingest_unaffected(
        self, mini_repo: Path, tmp_path: Path, monkeypatch, auth_user
    ):
        import shutil
        import threading
        import time
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from app import config as app_config
        from app.main import app
        from app.services import ingestor as ing_mod

        _, _, headers = auth_user
        ing_mod._ingestion_jobs.clear()
        ing_mod._ingestion_store.clear()

        staging_parent = tmp_path / "cap_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        vstore = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_cap", collection_name="test_upload_cap"
        )
        emb_svc = create_mock_embedding_service()
        gate = threading.Event()
        real_scan = ing_mod.scan_eligible_file_paths

        def gated_scan(
            repo_root,
            max_file_size=ing_mod.DEFAULT_MAX_FILE_SIZE,
            progress_callback=None,
            max_files=None,
            cancel_check=None,
        ):
            gate.wait(timeout=3.0)
            return real_scan(
                repo_root,
                max_file_size=max_file_size,
                progress_callback=progress_callback,
                max_files=max_files,
                cancel_check=cancel_check,
            )

        monkeypatch.setattr(ing_mod, "scan_eligible_file_paths", gated_scan)
        monkeypatch.setattr(ing_mod, "clone_repository", lambda url, target_dir: shutil.copytree(mini_repo, target_dir))
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.config.settings", replace(app_config.settings, max_queued_ingestion_jobs=2))

        client = TestClient(app)
        repo_ids: list[str] = []
        try:
            r1 = client.post(
                "/api/ingest/upload",
                files=[("files", ("a.py", b"def a(): return 1\n", "text/x-python"))],
                data={"folder_name": "same-app", "relative_paths": ["a.py"]},
                headers=headers,
            )
            r2 = client.post(
                "/api/ingest/upload",
                files=[("files", ("b.py", b"def b(): return 2\n", "text/x-python"))],
                data={"folder_name": "same-app", "relative_paths": ["b.py"]},
                headers=headers,
            )
            assert r1.status_code == 200
            assert r2.status_code == 200
            id1 = r1.json()["repo_id"]
            id2 = r2.json()["repo_id"]
            assert id1 != id2
            repo_ids.extend([id1, id2])

            r3 = client.post(
                "/api/ingest/upload",
                files=[("files", ("c.py", b"def c(): return 3\n", "text/x-python"))],
                data={"folder_name": "same-app", "relative_paths": ["c.py"]},
                headers=headers,
            )
            assert r3.status_code == 429
            assert "queue is currently full" in r3.json()["detail"].lower()
        finally:
            gate.set()
            for rid in repo_ids:
                for _ in range(80):
                    st = ing_mod.get_ingestion_status(rid)
                    if st is not None and st.status in ("completed", "failed"):
                        break
                    time.sleep(0.05)

        gh_resp = client.post("/api/ingest", json={"repo_url": "https://github.com/test/mini_gh.git"}, headers=headers)
        assert gh_resp.status_code == 200
        gh_id = gh_resp.json()["repo_id"]
        for _ in range(80):
            st = ing_mod.get_ingestion_status(gh_id)
            if st is not None and st.status in ("completed", "failed"):
                assert st.status == "completed"
                break
            time.sleep(0.05)
        assert list(staging_parent.iterdir()) == []


class TestResumableBatchedUploadSessions:
    """Tests for large resumable batched uploads, transactional retries, disk checks, streaming, and cleanup."""

    def test_resumable_batched_upload_session_finalize_and_streaming_batches(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import time
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from app import config as app_config
        from app.main import app
        from app.services import ingestor as ing_mod
        from app.services import upload_sessions as up_mod

        _, _, headers = auth_user
        ing_mod._ingestion_jobs.clear()
        ing_mod._ingestion_store.clear()
        up_mod.clear_all_upload_sessions()

        staging_parent = tmp_path / "session_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        # Force tiny streaming batch size (2 files at a time) across 5 uploaded files
        monkeypatch.setattr(
            "app.config.settings",
            replace(
                app_config.settings,
                upload_batch_max_files=3,
                upload_batch_max_bytes=50_000,
                max_upload_total_bytes=200_000,
                max_repo_disk_bytes=200_000,
                max_files_per_repo=20,
                max_chunks_per_repo=500,
                ingest_file_batch_size=2,
            ),
        )

        vstore = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_batch", collection_name="test_batch"
        )
        emb_svc = create_mock_embedding_service()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

        client = TestClient(app)
        create_resp = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "BigMonorepo", "total_files": 5, "total_bytes": 512},
            headers=headers,
        )
        assert create_resp.status_code == 200
        sess = create_resp.json()
        sid = sess["session_id"]
        assert sess["max_batch_files"] == 3
        assert sess["max_batch_bytes"] == 50_000

        # Batch 0 (3 files: 2 code + 1 ignored archive)
        b0 = client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("a.py", b"def alpha():\n    return 1\n", "text/x-python")),
                ("files", ("b.py", b"def beta():\n    return 2\n", "text/x-python")),
                ("files", ("skip.zip", b"PK\x03\x04", "application/zip")),
            ],
            data={"session_id": sid, "batch_index": "0", "relative_paths": ["pkg/a.py", "pkg/b.py", "skip.zip"]},
            headers=headers,
        )
        assert b0.status_code == 200
        b0_json = b0.json()
        assert b0_json["batch_files_staged"] == 2
        assert b0_json["batch_files_ignored"] == 1
        assert b0_json["already_committed"] is False

        # Re-submitting committed batch 0 is idempotent (no duplicate path error)
        b0_idem = client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("a.py", b"def alpha():\n    return 1\n", "text/x-python")),
                ("files", ("b.py", b"def beta():\n    return 2\n", "text/x-python")),
                ("files", ("skip.zip", b"PK\x03\x04", "application/zip")),
            ],
            data={"session_id": sid, "batch_index": "0", "relative_paths": ["pkg/a.py", "pkg/b.py", "skip.zip"]},
            headers=headers,
        )
        assert b0_idem.status_code == 200
        assert b0_idem.json()["already_committed"] is True

        # Batch 1 failed mid-way due to bad path traversal -> must rollback batch 1 so retry succeeds
        b1_fail = client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("c.py", b"def gamma():\n    return 3\n", "text/x-python")),
                ("files", ("evil.py", b"bad", "text/x-python")),
            ],
            data={"session_id": sid, "batch_index": "1", "relative_paths": ["pkg/c.py", "../evil.py"]},
            headers=headers,
        )
        assert b1_fail.status_code == 400

        # Retry batch 1 cleanly with valid paths
        b1_retry = client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("c.py", b"def gamma():\n    return 3\n", "text/x-python")),
                ("files", ("main.py", b"from pkg.a import alpha\n", "text/x-python")),
                ("files", ("README.md", b"# BigMonorepo\nDocs here.\n", "text/markdown")),
            ],
            data={
                "session_id": sid,
                "batch_index": "1",
                "relative_paths": ["pkg/c.py", "main.py", "README.md"],
            },
            headers=headers,
        )
        assert b1_retry.status_code == 200
        assert b1_retry.json()["staged_files_count"] == 5

        fin = client.post("/api/ingest/upload/finalize", json={"session_id": sid}, headers=headers)
        assert fin.status_code == 200
        repo_id = fin.json()["repo_id"]
        assert fin.json()["repo_url"] == "local://BigMonorepo"

        final_st = None
        for _ in range(100):
            st = client.get(f"/api/ingest/{repo_id}/status", headers=headers).json()
            if st["status"] in ("completed", "failed"):
                final_st = st
                break
            time.sleep(0.05)

        assert final_st is not None
        assert final_st["status"] == "completed"
        assert final_st["current_stage"] == "completed"
        assert final_st["progress_percentage"] == 100.0
        assert final_st["summary"]["files_processed"] == 5
        assert {c.file_path for c in vstore.get_repo_chunks(repo_id)} == {
            "pkg/a.py", "pkg/b.py", "pkg/c.py", "main.py", "README.md"
        }
        assert list(staging_parent.iterdir()) == []

    def test_upload_session_limits_disk_space_check_cleanup_and_streaming_chunk_cap(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import shutil
        import time
        from collections import namedtuple
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from app import config as app_config
        from app.main import app
        from app.services import ingestor as ing_mod
        from app.services import upload_sessions as up_mod

        user, _, headers = auth_user
        up_mod.clear_all_upload_sessions()
        ing_mod._ingestion_jobs.clear()

        staging_parent = tmp_path / "sess_guard"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        # 1. Disk space exhaustion check cleans temp dir cleanly
        DiskUsage = namedtuple("DiskUsage", "total used free")
        monkeypatch.setattr(shutil, "disk_usage", lambda p: DiskUsage(10_000, 9_900, 100))
        with pytest.raises(ValueError, match="Insufficient"):
            up_mod.create_upload_session(user_id=user.id, folder_name="LowDisk", total_files=2, total_bytes=1000)
        assert list(staging_parent.iterdir()) == []

        # Restore healthy disk usage
        monkeypatch.setattr(shutil, "disk_usage", lambda p: DiskUsage(100_000_000_000, 10_000_000, 90_000_000_000))
        monkeypatch.setattr(
            "app.config.settings",
            replace(
                app_config.settings,
                upload_batch_max_files=2,
                upload_batch_max_bytes=120,
                max_upload_total_bytes=200,
                max_repo_disk_bytes=200,
                max_files_per_repo=5,
                max_chunks_per_repo=2,
                ingest_file_batch_size=1,
            ),
        )

        client = TestClient(app)

        # Exceed total file limit
        assert client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "TooMany", "total_files": 6, "total_bytes": 50},
            headers=headers,
        ).status_code == 400

        # Exceed total size limit
        assert client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "TooBig", "total_files": 2, "total_bytes": 201},
            headers=headers,
        ).status_code == 400

        # Create valid session and verify cancel deletes temp dir
        s_cancel = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "CancelMe", "total_files": 2, "total_bytes": 40},
            headers=headers,
        ).json()["session_id"]
        assert client.delete(f"/api/ingest/upload/sessions/{s_cancel}", headers=headers).status_code == 200
        assert list(staging_parent.iterdir()) == []

        # Expired session auto-cleans temp dir
        s_exp = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "ExpireMe", "total_files": 1, "total_bytes": 20},
            headers=headers,
        ).json()["session_id"]
        assert up_mod.cleanup_expired_upload_sessions(now_ts=time.time() + 999_999) >= 1
        assert list(staging_parent.iterdir()) == []

        # Batch size / count + duplicate path + symlink + streaming chunk limit enforcement
        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_cap2", collection_name="test_cap2")
        emb_svc = create_mock_embedding_service()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)

        s_lim = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "ChunkCap", "total_files": 3, "total_bytes": 150},
            headers=headers,
        ).json()["session_id"]

        # Exceed per-batch file count (2)
        assert client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("1.py", b"x=1", "text/x-python")),
                ("files", ("2.py", b"x=2", "text/x-python")),
                ("files", ("3.py", b"x=3", "text/x-python")),
            ],
            data={"session_id": s_lim, "batch_index": "0", "relative_paths": ["a.py", "b.py", "c.py"]},
            headers=headers,
        ).status_code == 400

        # Stage 3 files generating > max_chunks_per_repo (2)
        assert client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("f1.py", b"def f1():\n    return 1\n", "text/x-python")),
                ("files", ("f2.py", b"def f2():\n    return 2\n", "text/x-python")),
            ],
            data={"session_id": s_lim, "batch_index": "0", "relative_paths": ["f1.py", "f2.py"]},
            headers=headers,
        ).status_code == 200
        # Duplicate path across batches fails cleanly
        assert client.post(
            "/api/ingest/upload/batch",
            files=[("files", ("f1.py", b"def dup():\n    return 0\n", "text/x-python"))],
            data={"session_id": s_lim, "batch_index": "1", "relative_paths": ["f1.py"]},
            headers=headers,
        ).status_code == 400
        assert client.post(
            "/api/ingest/upload/batch",
            files=[("files", ("f3.py", b"def f3():\n    return 3\n", "text/x-python"))],
            data={"session_id": s_lim, "batch_index": "1", "relative_paths": ["f3.py"]},
            headers=headers,
        ).status_code == 200

        fin = client.post("/api/ingest/upload/finalize", json={"session_id": s_lim}, headers=headers)
        assert fin.status_code == 200
        repo_id = fin.json()["repo_id"]
        final_st = None
        for _ in range(100):
            st = client.get(f"/api/ingest/{repo_id}/status", headers=headers).json()
            if st["status"] in ("completed", "failed"):
                final_st = st
                break
            time.sleep(0.05)

        assert final_st is not None
        assert final_st["status"] == "failed"
        assert "chunks" in (final_st["error_message"] or "")
        # Verify rollback removed partial vectors from earlier streaming batch
        assert vstore.count(repo_id=repo_id) == 0
        assert list(staging_parent.iterdir()) == []
    def test_background_job_cancellation_rolls_back_and_cleans_up(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import threading
        import time
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from app import config as app_config
        from app.main import app
        from app.services import ingestor as ing_mod

        _, _, headers = auth_user
        ing_mod._ingestion_jobs.clear()
        staging_parent = tmp_path / "cancel_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )
        monkeypatch.setattr(
            "app.config.settings",
            replace(app_config.settings, ingest_file_batch_size=1),
        )

        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_canc", collection_name="test_canc")
        emb_svc = create_mock_embedding_service()
        entered = threading.Event()
        release = threading.Event()
        real_read = ing_mod._read_processed_file

        def slow_read(*args, **kwargs):
            entered.set()
            release.wait(timeout=3.0)
            return real_read(*args, **kwargs)

        monkeypatch.setattr(ing_mod, "_read_processed_file", slow_read)
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)

        client = TestClient(app)
        resp = client.post(
            "/api/ingest/upload",
            files=[
                ("files", ("a.py", b"def a(): return 1\n", "text/x-python")),
                ("files", ("b.py", b"def b(): return 2\n", "text/x-python")),
            ],
            data={"folder_name": "CancApp", "relative_paths": ["a.py", "b.py"]},
            headers=headers,
        )
        assert resp.status_code == 200
        repo_id = resp.json()["repo_id"]

        assert entered.wait(timeout=3.0)
        cancel_resp = client.post(f"/api/ingest/{repo_id}/cancel", headers=headers)
        assert cancel_resp.status_code == 200
        release.set()

        final_st = None
        for _ in range(80):
            st = client.get(f"/api/ingest/{repo_id}/status", headers=headers).json()
            if st["status"] in ("completed", "failed"):
                final_st = st
                break
            time.sleep(0.05)

        assert final_st is not None
        assert final_st["status"] == "failed"
        assert "cancel" in (final_st["error_message"] or "").lower()
        assert vstore.count(repo_id=repo_id) == 0
        assert list(staging_parent.iterdir()) == []

    def test_mid_embedding_cancellation_interrupts_batch_and_converges_status(
        self, tmp_path: Path, monkeypatch, auth_user
    ):
        import threading
        import time
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from app import config as app_config
        from app.main import app
        from app.services import ingestor as ing_mod
        from app.services import upload_sessions as up_mod

        _, _, headers = auth_user
        up_mod.clear_all_upload_sessions()
        ing_mod._ingestion_jobs.clear()
        ing_mod._cancelled_jobs.clear()

        staging_parent = tmp_path / "sess_mid_embed_cancel"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )
        monkeypatch.setattr(
            "app.config.settings",
            replace(
                app_config.settings,
                upload_batch_max_files=10,
                upload_batch_max_bytes=1_000_000,
                max_upload_total_bytes=1_000_000,
                max_repo_disk_bytes=1_000_000,
                max_files_per_repo=100,
                max_chunks_per_repo=100,
                ingest_file_batch_size=64,
                local_embedding_batch_size=1,
            ),
        )

        vstore = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_mid_embed_cancel",
            collection_name="test_mid_embed_cancel",
        )
        emb_svc = create_mock_embedding_service()
        real_embed_chunks = emb_svc.embed_chunks

        embed_calls = 0
        first_batch_entered = threading.Event()
        release_first_batch = threading.Event()

        def controlled_embed_chunks(chunks):
            nonlocal embed_calls
            embed_calls += 1
            if embed_calls == 1:
                first_batch_entered.set()
                release_first_batch.wait(timeout=5)
            return real_embed_chunks(chunks)

        emb_svc.embed_chunks = controlled_embed_chunks
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb_svc)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)

        client = TestClient(app)
        sess = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "SlowEmbedProj", "total_files": 4, "total_bytes": 240},
            headers=headers,
        ).json()["session_id"]

        assert client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", (f"m{i}.py", f"def fn_{i}():\n    return {i}\n".encode(), "text/x-python"))
                for i in range(4)
            ],
            data={
                "session_id": sess,
                "batch_index": "0",
                "relative_paths": [f"m{i}.py" for i in range(4)],
            },
            headers=headers,
        ).status_code == 200

        fin = client.post("/api/ingest/upload/finalize", json={"session_id": sess}, headers=headers)
        assert fin.status_code == 200
        repo_id = fin.json()["repo_id"]

        # Wait until background worker enters its first embedding sub-batch
        assert first_batch_entered.wait(timeout=5)

        pre_cancel = client.get(f"/api/ingest/{repo_id}/status", headers=headers)
        assert pre_cancel.status_code == 200
        assert pre_cancel.json()["status"] == "running"
        assert pre_cancel.json()["current_stage"] == "embedding"

        # Cancel mid-embedding: must return 200 and immediately expose cancelling stage
        cancel_resp = client.post(f"/api/ingest/{repo_id}/cancel", headers=headers)
        assert cancel_resp.status_code == 200

        cancelling_st = client.get(f"/api/ingest/{repo_id}/status", headers=headers)
        assert cancelling_st.status_code == 200
        assert cancelling_st.json()["current_stage"] == "cancelling"

        release_first_batch.set()

        final_st = None
        for _ in range(100):
            st = client.get(f"/api/ingest/{repo_id}/status", headers=headers).json()
            if st["status"] in ("completed", "failed"):
                final_st = st
                break
            time.sleep(0.05)

        assert final_st is not None
        assert final_st["status"] == "failed"
        assert final_st["current_stage"] == "cancelled"
        assert "cancel" in (final_st["error_message"] or "").lower()
        # Interrupted after sub-batch 1 instead of running all 4 embedding sub-batches
        assert embed_calls == 1
        assert vstore.count(repo_id=repo_id) == 0
        assert list(staging_parent.iterdir()) == []

        # Duplicate cancel after terminal state returns 404 while status still returns 200
        assert client.post(f"/api/ingest/{repo_id}/cancel", headers=headers).status_code == 404
        terminal_poll = client.get(f"/api/ingest/{repo_id}/status", headers=headers)
        assert terminal_poll.status_code == 200
        assert terminal_poll.json()["current_stage"] == "cancelled"


