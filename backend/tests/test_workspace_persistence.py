"""PostgreSQL integration tests for Phase 3 Saved Projects and Persistent Chat History."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import time
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.main import app
from app.schemas import ChatResponse, Citation, CodeChunk, IngestionStatusResponse
from app.services import ingestor as ing_mod
from app.services import upload_sessions as up_mod
from app.services.auth import update_project_index_status
from app.services.database import (
    IngestionJobModel,
    SavedProjectModel,
    UploadSessionModel,
    dispose_engines,
    get_db_session,
)
from app.services.project_understanding import _summary_disk_path
from app.services.vector_store import ChromaVectorStore
from app.services.workspace_store import (
    create_chat_session,
    get_chat_session,
)


def _sample_chunk(chunk_id: str, repo_id: str, file_path: str, content: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language="Python",
        symbol_name="sample_fn",
        symbol_type="function",
        start_line=1,
        end_line=5,
        content=content,
    )


class TestSavedProjectsAPI:
    def test_saved_projects_requires_authentication(self, isolated_pg_test_db):
        client = TestClient(app)
        assert client.get("/api/projects").status_code == 401
        assert client.get("/api/projects/repo_any").status_code == 401
        assert client.delete("/api/projects/repo_any").status_code == 401

    def test_list_and_get_saved_projects_strictly_user_scoped(self, create_test_user, isolated_pg_test_db):
        alice, _, alice_headers = create_test_user(
            email="alice_proj@example.com",
            owned_repos=["alice_repo_a"],
        )
        bob, _, bob_headers = create_test_user(
            email="bob_proj@example.com",
            owned_repos=["bob_repo_b"],
        )

        update_project_index_status(
            "alice_repo_a",
            user_id=alice.id,
            indexing_status="completed",
            total_files_discovered=12,
            supported_files=10,
            ignored_files=2,
            files_processed=10,
            total_chunks=24,
            indexed_chunks=24,
            language_counts={"Python": 8, "TypeScript": 2},
            custom_db_url=isolated_pg_test_db,
        )
        create_chat_session(alice.id, "alice_repo_a", title="Architecture Q&A", custom_db_url=isolated_pg_test_db)

        client = TestClient(app)

        alice_list = client.get("/api/projects", headers=alice_headers)
        assert alice_list.status_code == 200
        body = alice_list.json()
        assert body["total"] == 1
        assert body["projects"][0]["repo_id"] == "alice_repo_a"
        assert body["projects"][0]["files_processed"] == 10
        assert body["projects"][0]["indexed_chunks"] == 24
        assert body["projects"][0]["language_counts"] == {"Python": 8, "TypeScript": 2}
        assert body["projects"][0]["chat_sessions_count"] == 1

        bob_list = client.get("/api/projects", headers=bob_headers)
        assert bob_list.status_code == 200
        assert [p["repo_id"] for p in bob_list.json()["projects"]] == ["bob_repo_b"]

        assert client.get("/api/projects/alice_repo_a", headers=alice_headers).status_code == 200
        assert client.get("/api/projects/alice_repo_a", headers=bob_headers).status_code == 404
        assert client.get("/api/projects/nonexistent_repo", headers=alice_headers).status_code == 404

    def test_delete_project_removes_only_owners_chromadb_cache_and_postgres_records(
        self,
        tmp_path: Path,
        monkeypatch,
        create_test_user,
        isolated_pg_test_db,
    ):
        alice, _, alice_headers = create_test_user(
            email="alice_del@example.com",
            owned_repos=["repo_alice_del"],
        )
        bob, _, bob_headers = create_test_user(
            email="bob_keep@example.com",
            owned_repos=["repo_bob_keep"],
        )

        store = ChromaVectorStore(persist_dir=tmp_path / "chroma_del", collection_name="test_del_col")
        store.upsert_chunks(
            [_sample_chunk("a1", "repo_alice_del", "app/a.py", "def alice_fn():\n    return 1")],
            [[0.1, 0.2, 0.3]],
        )
        store.upsert_chunks(
            [_sample_chunk("b1", "repo_bob_keep", "app/b.py", "def bob_fn():\n    return 2")],
            [[0.3, 0.2, 0.1]],
        )
        monkeypatch.setattr("app.services.workspace_store.get_vector_store", lambda: store)

        # Create cached disk summary for repo_alice_del to confirm cleanup
        summary_path = _summary_disk_path("repo_alice_del", persist_dir=store.persist_dir)
        assert summary_path is not None
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text('{"repo_id": "repo_alice_del"}', encoding="utf-8")

        created_session = create_chat_session(
            alice.id,
            "repo_alice_del",
            title="Will cascade delete",
            custom_db_url=isolated_pg_test_db,
        )

        client = TestClient(app)

        # Bob cannot delete Alice's project
        cross_delete = client.delete("/api/projects/repo_alice_del", headers=bob_headers)
        assert cross_delete.status_code == 404
        assert len(store.get_repo_chunks("repo_alice_del")) == 1

        # Alice deletes her own project cleanly via API
        res = client.delete("/api/projects/repo_alice_del", headers=alice_headers)
        assert res.status_code == 200
        payload = res.json()
        assert payload["deleted"] is True
        assert payload["repo_id"] == "repo_alice_del"
        assert payload["deleted_vectors"] == 1
        assert payload["deleted_chat_sessions"] == 1

        # Owner's ChromaDB chunks, disk summary, Postgres project, and Postgres chat session are gone
        assert store.get_repo_chunks("repo_alice_del") == []
        assert not summary_path.exists()
        assert client.get("/api/projects/repo_alice_del", headers=alice_headers).status_code == 404
        assert client.get(f"/api/chat/sessions/{created_session.id}", headers=alice_headers).status_code == 404

        # Another user's ChromaDB chunks and project record remain completely intact
        assert len(store.get_repo_chunks("repo_bob_keep")) == 1
        assert client.get("/api/projects/repo_bob_keep", headers=bob_headers).status_code == 200

    def test_delete_project_blocks_while_ingestion_is_active(self, create_test_user, isolated_pg_test_db):
        alice, _, alice_headers = create_test_user(owned_repos=["repo_active_ing"])
        with ing_mod._jobs_lock:
            ing_mod._ingestion_jobs["repo_active_ing"] = IngestionStatusResponse(
                repo_id="repo_active_ing",
                repo_url="https://github.com/test/active.git",
                current_stage="embedding",
                status="running",
                progress_percentage=40.0,
            )
            ing_mod._job_owners["repo_active_ing"] = alice.id

        client = TestClient(app)
        resp = client.delete("/api/projects/repo_active_ing", headers=alice_headers)
        assert resp.status_code == 409
        assert "in progress" in resp.json()["detail"].lower()

        # Verify project record remains in PostgreSQL
        assert client.get("/api/projects/repo_active_ing", headers=alice_headers).status_code == 200


class TestPersistentChatHistory:
    def test_chat_sessions_crud_persistence_and_simulated_restart(
        self,
        monkeypatch,
        create_test_user,
        isolated_pg_test_db,
    ):
        _, _, alice_headers = create_test_user(
            email="alice_chat@example.com",
            owned_repos=["chat_repo_1"],
        )

        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = [
            ChatResponse(
                answer="FastAPI routes are registered in main.py [Source 1].",
                citations=[
                    Citation(
                        citation_id=1,
                        file_path="backend/app/main.py",
                        start_line=10,
                        end_line=25,
                        symbol_name="app",
                        symbol_type="module",
                        chunk_id="chunk_main_1",
                        snippet="app.include_router(chat_router)",
                    )
                ],
                retrieved_chunks_count=1,
                distinct_files_count=1,
                evidence_scope="partial",
                query_intent="architecture",
                retrieval_passes=2,
                context_tokens_used=180,
                repo_id="chat_repo_1",
            ),
            ChatResponse(
                answer="Auth uses JWT tokens in auth.py [Source 1].",
                citations=[],
                retrieved_chunks_count=1,
                distinct_files_count=1,
                evidence_scope="partial",
                query_intent="auth",
                retrieval_passes=1,
                context_tokens_used=120,
                repo_id="chat_repo_1",
            ),
        ]
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        client = TestClient(app)

        # 1. Auto-create a session when calling POST /api/chat without session_id
        first_chat = client.post(
            "/api/chat",
            json={
                "repo_id": "chat_repo_1",
                "question": "Where are the FastAPI routers registered?",
                "search_mode": "hybrid",
            },
            headers=alice_headers,
        )
        assert first_chat.status_code == 200
        first_payload = first_chat.json()
        auto_session_id = first_payload["session_id"]
        assert auto_session_id

        # 2. Explicitly create another named session and append a turn to it
        create_res = client.post(
            "/api/repos/chat_repo_1/chat/sessions",
            json={"title": "Auth Deep Dive"},
            headers=alice_headers,
        )
        assert create_res.status_code == 201
        manual_session = create_res.json()
        assert manual_session["title"] == "Auth Deep Dive"

        second_chat = client.post(
            "/api/chat",
            json={
                "repo_id": "chat_repo_1",
                "question": "How is JWT auth verified?",
                "search_mode": "semantic",
                "session_id": manual_session["id"],
            },
            headers=alice_headers,
        )
        assert second_chat.status_code == 200
        assert second_chat.json()["session_id"] == manual_session["id"]

        # 3. Simulated backend restart: drop all pooled SQLAlchemy engines and rebuild TestClient
        dispose_engines()
        restarted_client = TestClient(app)

        sessions_list = restarted_client.get(
            "/api/repos/chat_repo_1/chat/sessions",
            headers=alice_headers,
        )
        assert sessions_list.status_code == 200
        sessions_data = sessions_list.json()
        assert sessions_data["total"] == 2
        session_ids = {s["id"] for s in sessions_data["sessions"]}
        assert {auto_session_id, manual_session["id"]} == session_ids

        # Reopen auto-created session & inspect persisted messages + citations ordering
        detail_res = restarted_client.get(
            f"/api/chat/sessions/{auto_session_id}",
            headers=alice_headers,
        )
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert len(detail["messages"]) == 2
        assert detail["messages"][0]["role"] == "user"
        assert detail["messages"][0]["content"] == "Where are the FastAPI routers registered?"
        assert detail["messages"][1]["role"] == "assistant"
        assert detail["messages"][1]["citations"][0]["file_path"] == "backend/app/main.py"
        assert detail["messages"][1]["search_mode"] == "hybrid"
        assert detail["messages"][1]["retrieval_passes"] == 2

        # 4. Rename session
        rename_res = restarted_client.patch(
            f"/api/chat/sessions/{auto_session_id}",
            json={"title": "Router Registration Notes"},
            headers=alice_headers,
        )
        assert rename_res.status_code == 200
        assert rename_res.json()["title"] == "Router Registration Notes"

        # Blank rename rejected
        bad_rename = restarted_client.patch(
            f"/api/chat/sessions/{auto_session_id}",
            json={"title": "   "},
            headers=alice_headers,
        )
        assert bad_rename.status_code == 422

        # 5. Delete session cascades its messages
        del_res = restarted_client.delete(
            f"/api/chat/sessions/{auto_session_id}",
            headers=alice_headers,
        )
        assert del_res.status_code == 200
        assert del_res.json() == {"deleted": True, "session_id": auto_session_id}
        assert restarted_client.get(f"/api/chat/sessions/{auto_session_id}", headers=alice_headers).status_code == 404

    def test_cross_user_and_cross_repo_chat_session_isolation(
        self,
        monkeypatch,
        create_test_user,
        isolated_pg_test_db,
    ):
        alice, _, alice_headers = create_test_user(
            email="alice_iso@example.com",
            owned_repos=["iso_repo_a", "iso_repo_b"],
        )
        _, _, bob_headers = create_test_user(
            email="bob_iso@example.com",
            owned_repos=["bob_iso_repo"],
        )

        alice_session = create_chat_session(
            alice.id,
            "iso_repo_a",
            title="Alice Private Session",
            custom_db_url=isolated_pg_test_db,
        )

        mock_rag = MagicMock()
        monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: mock_rag)

        client = TestClient(app)

        # Unauthenticated session endpoints reject with 401
        assert client.get("/api/repos/iso_repo_a/chat/sessions").status_code == 401
        assert client.get(f"/api/chat/sessions/{alice_session.id}").status_code == 401

        # Cross-user IDOR returns uniform 404 on every session endpoint
        assert client.get("/api/repos/iso_repo_a/chat/sessions", headers=bob_headers).status_code == 404
        assert client.post("/api/repos/iso_repo_a/chat/sessions", json={"title": "Hijack"}, headers=bob_headers).status_code == 404
        assert client.get(f"/api/chat/sessions/{alice_session.id}", headers=bob_headers).status_code == 404
        assert client.patch(f"/api/chat/sessions/{alice_session.id}", json={"title": "Hijack"}, headers=bob_headers).status_code == 404
        assert client.delete(f"/api/chat/sessions/{alice_session.id}", headers=bob_headers).status_code == 404

        # Cross-user session_id injection in POST /api/chat fails BEFORE invoking RAG
        cross_chat = client.post(
            "/api/chat",
            json={
                "repo_id": "bob_iso_repo",
                "question": "Attempt injection",
                "session_id": alice_session.id,
            },
            headers=bob_headers,
        )
        assert cross_chat.status_code == 404
        mock_rag.answer_question.assert_not_called()

        # Cross-repo session_id reuse even by the same owner returns 404 BEFORE invoking RAG
        wrong_repo_chat = client.post(
            "/api/chat",
            json={
                "repo_id": "iso_repo_b",
                "question": "Wrong repo session",
                "session_id": alice_session.id,
            },
            headers=alice_headers,
        )
        assert wrong_repo_chat.status_code == 404
        mock_rag.answer_question.assert_not_called()
        assert get_chat_session(alice.id, alice_session.id, custom_db_url=isolated_pg_test_db).messages == []


def _simulate_backend_restart() -> None:
    """Wipe all volatile in-memory ingestion/upload/DB engine caches to simulate process restart."""
    with ing_mod._jobs_lock:
        ing_mod._ingestion_jobs.clear()
        ing_mod._job_owners.clear()
        ing_mod._job_db_urls.clear()
        ing_mod._active_urls.clear()
        ing_mod._cancelled_jobs.clear()
        ing_mod._ingestion_store.clear()
    with up_mod._SESSIONS_LOCK:
        up_mod._UPLOAD_SESSIONS.clear()
    dispose_engines()


def _make_deterministic_embedder():
    mock_embedder = MagicMock()
    mock_embedder.embed_chunks.side_effect = lambda chunks: [[0.1] * 8 for _ in chunks]
    mock_embedder.embed_texts.side_effect = lambda texts: [[0.1] * 8 for _ in texts]
    return mock_embedder


class TestIngestionAndUploadRestartRecovery:
    def test_ingestion_job_restart_recovery_states_ownership_and_late_worker_guard(
        self,
        tmp_path: Path,
        monkeypatch,
        create_test_user,
        isolated_pg_test_db: str,
    ):
        alice, _, alice_headers = create_test_user(email="alice_rec_job@example.com")
        _, _, bob_headers = create_test_user(email="bob_rec_job@example.com")

        sample_repo = tmp_path / "rec_sample_repo"
        sample_repo.mkdir()
        (sample_repo / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_rec_jobs", collection_name="test_rec_jobs")
        emb = _make_deterministic_embedder()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.embeddings.preload_embedding_model", lambda: True)
        monkeypatch.setattr(ing_mod, "clone_repository", lambda url, td: shutil.copytree(sample_repo, td))

        pre_client = TestClient(app)

        # 1. Completed job must survive restart intact
        done_resp = pre_client.post(
            "/api/ingest",
            json={"repo_url": "https://github.com/org/completed-repo.git"},
            headers=alice_headers,
        )
        assert done_resp.status_code == 200
        completed_id = done_resp.json()["repo_id"]
        for _ in range(80):
            st = pre_client.get(f"/api/ingest/{completed_id}/status", headers=alice_headers).json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st["status"] == "completed"
        assert vstore.count(repo_id=completed_id) > 0

        # 2. Prevent background worker execution for simulated queued / running / cancelling crash states
        monkeypatch.setattr(ing_mod._ingest_executor, "submit", lambda *a, **kw: MagicMock())

        queued_resp = pre_client.post(
            "/api/ingest",
            json={"repo_url": "https://github.com/org/crashed-queued.git"},
            headers=alice_headers,
        )
        assert queued_resp.status_code == 200
        queued_id = queued_resp.json()["repo_id"]

        running_resp = pre_client.post(
            "/api/ingest",
            json={"repo_url": "https://github.com/org/crashed-running.git"},
            headers=alice_headers,
        )
        assert running_resp.status_code == 200
        running_id = running_resp.json()["repo_id"]
        ing_mod._update_job(
            running_id,
            current_stage="embedding",
            status="running",
            progress_percentage=55.0,
            processed_files=4,
            total_files=8,
            processed_chunks=12,
            total_chunks=24,
        )
        update_project_index_status(
            running_id,
            user_id=alice.id,
            indexing_status="running",
            custom_db_url=isolated_pg_test_db,
        )

        cancelling_resp = pre_client.post(
            "/api/ingest",
            json={"repo_url": "https://github.com/org/crashed-cancelling.git"},
            headers=alice_headers,
        )
        assert cancelling_resp.status_code == 200
        cancelling_id = cancelling_resp.json()["repo_id"]
        ing_mod._update_job(
            cancelling_id,
            current_stage="embedding",
            status="running",
            progress_percentage=40.0,
        )
        assert pre_client.post(f"/api/ingest/{cancelling_id}/cancel", headers=alice_headers).status_code == 200

        # Simulate backend crash & cold restart running real FastAPI lifespan startup recovery
        _simulate_backend_restart()

        with TestClient(app) as restarted_client:
            # Completed job returns 200 with full summary and untouched Chroma vectors
            c_res = restarted_client.get(f"/api/ingest/{completed_id}/status", headers=alice_headers)
            assert c_res.status_code == 200
            assert c_res.json()["status"] == "completed"
            assert c_res.json()["summary"]["files_processed"] == 1
            assert vstore.count(repo_id=completed_id) > 0

            # Queued job recovered to failed + unblocked for project deletion
            q_res = restarted_client.get(f"/api/ingest/{queued_id}/status", headers=alice_headers)
            assert q_res.status_code == 200
            assert q_res.json()["status"] == "failed"
            assert q_res.json()["current_stage"] == "failed"
            assert "restart" in (q_res.json()["error_message"] or "").lower()

            # Running job recovered to failed with stage context & never marked completed
            r_res = restarted_client.get(f"/api/ingest/{running_id}/status", headers=alice_headers)
            assert r_res.status_code == 200
            assert r_res.json()["status"] == "failed"
            assert r_res.json()["current_stage"] == "failed"
            assert "embedding" in (r_res.json()["error_message"] or "").lower()
            assert "restart" in (r_res.json()["error_message"] or "").lower()

            # Cancelling job recovered cleanly as cancelled (not auto-resumed)
            k_res = restarted_client.get(f"/api/ingest/{cancelling_id}/status", headers=alice_headers)
            assert k_res.status_code == 200
            assert k_res.json()["status"] == "failed"
            assert k_res.json()["current_stage"] == "cancelled"
            assert "cancel" in (k_res.json()["error_message"] or "").lower()

            # Cross-user isolation must remain enforced across restart
            for rid in (completed_id, queued_id, running_id, cancelling_id):
                assert restarted_client.get(f"/api/ingest/{rid}/status", headers=bob_headers).status_code == 404
                assert restarted_client.post(f"/api/ingest/{rid}/cancel", headers=bob_headers).status_code == 404

            # Late background worker cannot overwrite recovered failed/cancelled DB rows
            ing_mod._persist_job_update(
                running_id,
                current_stage="completed",
                status="completed",
                progress_percentage=100.0,
                indexed_chunks=24,
                custom_db_url=isolated_pg_test_db,
            )
            ing_mod._persist_job_update(
                cancelling_id,
                current_stage="completed",
                status="completed",
                progress_percentage=100.0,
                indexed_chunks=24,
                custom_db_url=isolated_pg_test_db,
            )
            assert restarted_client.get(f"/api/ingest/{running_id}/status", headers=alice_headers).json()["status"] == "failed"
            assert restarted_client.get(f"/api/ingest/{cancelling_id}/status", headers=alice_headers).json()["current_stage"] == "cancelled"

            # Delete recovered failed project without false 409 lock
            del_res = restarted_client.delete(f"/api/projects/{queued_id}", headers=alice_headers)
            assert del_res.status_code == 200

        # Verify SavedProjectModel statuses and Alembic schema revision in PostgreSQL
        with get_db_session(isolated_pg_test_db) as session:
            rev = session.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            assert rev == "20261228_0003"
            proj_done = session.execute(
                select(SavedProjectModel).where(SavedProjectModel.repo_id == completed_id)
            ).scalar_one_or_none()
            proj_run = session.execute(
                select(SavedProjectModel).where(SavedProjectModel.repo_id == running_id)
            ).scalar_one_or_none()
            proj_canc = session.execute(
                select(SavedProjectModel).where(SavedProjectModel.repo_id == cancelling_id)
            ).scalar_one_or_none()
            assert proj_done is not None and proj_done.indexing_status == "completed"
            assert proj_run is not None and proj_run.indexing_status == "failed"
            assert proj_canc is not None and proj_canc.indexing_status == "failed"

        # Repeated startup recovery must be strictly idempotent
        second_stats = ing_mod.recover_interrupted_ingestion_jobs(custom_db_url=isolated_pg_test_db)
        assert second_stats == {
            "recovered_jobs": 0,
            "recovered_cancelled_jobs": 0,
            "recovered_projects": 0,
        }

    def test_upload_session_restart_recovery_resume_and_missing_files_handling(
        self,
        tmp_path: Path,
        monkeypatch,
        create_test_user,
        isolated_pg_test_db: str,
    ):
        alice, _, alice_headers = create_test_user(email="alice_rec_up@example.com")
        _, _, bob_headers = create_test_user(email="bob_rec_up@example.com")

        staging_parent = tmp_path / "rec_upload_staging"
        staging_parent.mkdir()
        real_mkdtemp = ing_mod.tempfile.mkdtemp
        monkeypatch.setattr(
            ing_mod.tempfile,
            "mkdtemp",
            lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
        )

        vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_rec_up", collection_name="test_rec_up")
        emb = _make_deterministic_embedder()
        monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)
        monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)
        monkeypatch.setattr("app.services.embeddings.preload_embedding_model", lambda: True)

        pre_client = TestClient(app)

        # Session 1: Valid partial upload (batch 0 uploaded, batch 1 remaining)
        s_ok = pre_client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "RecoverProj", "total_files": 3, "total_bytes": 120},
            headers=alice_headers,
        ).json()["session_id"]
        assert pre_client.post(
            "/api/ingest/upload/batch",
            files=[
                ("files", ("a.py", b"def alpha():\n    return 1\n", "text/x-python")),
                ("files", ("README.md", b"# RecoverProj\n", "text/markdown")),
            ],
            data={
                "session_id": s_ok,
                "batch_index": "0",
                "relative_paths": ["pkg/a.py", "README.md"],
            },
            headers=alice_headers,
        ).status_code == 200

        # Session 2: Partial upload whose staging directory vanishes before restart
        s_lost = pre_client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "LostTmpProj", "total_files": 2, "total_bytes": 80},
            headers=alice_headers,
        ).json()["session_id"]
        assert pre_client.post(
            "/api/ingest/upload/batch",
            files=[("files", ("lost.py", b"x = 1\n", "text/x-python"))],
            data={"session_id": s_lost, "batch_index": "0", "relative_paths": ["lost.py"]},
            headers=alice_headers,
        ).status_code == 200
        lost_tmp_dir = up_mod._UPLOAD_SESSIONS[s_lost].tmp_dir
        shutil.rmtree(lost_tmp_dir)

        # Session 3: Expired upload session sitting open in DB across restart
        s_exp = pre_client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "ExpiredProj", "total_files": 1, "total_bytes": 40},
            headers=alice_headers,
        ).json()["session_id"]
        with get_db_session(isolated_pg_test_db) as session:
            row_exp = session.get(UploadSessionModel, s_exp)
            assert row_exp is not None
            row_exp.expires_at = datetime.now(timezone.utc) - timedelta(seconds=120)

        # Simulate backend restart invoking FastAPI lifespan startup recovery
        _simulate_backend_restart()

        with TestClient(app) as restarted_client:
            # Cross-user access must still return 404 after restart
            assert restarted_client.get(f"/api/ingest/upload/sessions/{s_ok}", headers=bob_headers).status_code == 404
            assert restarted_client.post("/api/ingest/upload/finalize", json={"session_id": s_ok}, headers=bob_headers).status_code == 404

            # Session 1 is recoverable with prior batches intact
            snap_ok = restarted_client.get(f"/api/ingest/upload/sessions/{s_ok}", headers=alice_headers)
            assert snap_ok.status_code == 200
            snap_ok_body = snap_ok.json()
            assert snap_ok_body["status"] == "open"
            assert snap_ok_body["recoverable"] is True
            assert snap_ok_body["recovery_status"] == "recoverable"
            assert snap_ok_body["completed_batches"] == [0]
            assert snap_ok_body["staged_files_count"] == 2

            # Idempotent retry of batch 0 + new batch 1 succeed after restart
            retry_b0 = restarted_client.post(
                "/api/ingest/upload/batch",
                files=[
                    ("files", ("a.py", b"def alpha():\n    return 1\n", "text/x-python")),
                    ("files", ("README.md", b"# RecoverProj\n", "text/markdown")),
                ],
                data={
                    "session_id": s_ok,
                    "batch_index": "0",
                    "relative_paths": ["pkg/a.py", "README.md"],
                },
                headers=alice_headers,
            )
            assert retry_b0.status_code == 200
            assert retry_b0.json()["already_committed"] is True

            b1 = restarted_client.post(
                "/api/ingest/upload/batch",
                files=[("files", ("main.py", b"from pkg.a import alpha\n", "text/x-python"))],
                data={"session_id": s_ok, "batch_index": "1", "relative_paths": ["main.py"]},
                headers=alice_headers,
            )
            assert b1.status_code == 200
            assert b1.json()["staged_files_count"] == 3

            fin = restarted_client.post(
                "/api/ingest/upload/finalize",
                json={"session_id": s_ok},
                headers=alice_headers,
            )
            assert fin.status_code == 200
            repo_id = fin.json()["repo_id"]
            for _ in range(80):
                st = restarted_client.get(f"/api/ingest/{repo_id}/status", headers=alice_headers).json()
                if st["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert st["status"] == "completed"
            assert {c.file_path for c in vstore.get_repo_chunks(repo_id)} == {
                "pkg/a.py",
                "README.md",
                "main.py",
            }

            # Verify associated repo_id persisted onto finalized UploadSessionModel
            with get_db_session(isolated_pg_test_db) as session:
                row_ok = session.get(UploadSessionModel, s_ok)
                assert row_ok is not None
                assert row_ok.repo_id == repo_id
                assert row_ok.status == "finalized"
                assert row_ok.recoverable is False
                assert row_ok.recovery_status == "non_recoverable"

            # Session 2 with deleted staging dir is explicitly marked failed & non-recoverable
            snap_lost = restarted_client.get(f"/api/ingest/upload/sessions/{s_lost}", headers=alice_headers)
            assert snap_lost.status_code == 200
            lost_body = snap_lost.json()
            assert lost_body["status"] == "failed"
            assert lost_body["recoverable"] is False
            assert lost_body["recovery_status"] == "non_recoverable"
            assert "missing" in (lost_body["error_message"] or "").lower()
            assert (
                restarted_client.post(
                    "/api/ingest/upload/finalize",
                    json={"session_id": s_lost},
                    headers=alice_headers,
                ).status_code
                == 400
            )

            # Session 3 expired across restart is marked failed & non-recoverable
            snap_exp = restarted_client.get(f"/api/ingest/upload/sessions/{s_exp}", headers=alice_headers)
            assert snap_exp.status_code == 200
            exp_body = snap_exp.json()
            assert exp_body["status"] == "failed"
            assert exp_body["recoverable"] is False
            assert exp_body["recovery_status"] == "non_recoverable"
            assert "expired" in (exp_body["error_message"] or "").lower()

        # Repeating startup recovery is idempotent and leaves zero open upload sessions
        repeat_upload_stats = up_mod.recover_upload_sessions(custom_db_url=isolated_pg_test_db)
        assert repeat_upload_stats == {"recovered": 0, "expired": 0, "invalidated": 0}
        assert list(staging_parent.iterdir()) == []

