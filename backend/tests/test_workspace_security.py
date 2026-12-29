"""HTTP integration & security tests for Phase 1 authentication, ownership, and telemetry isolation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy import select

from app.main import app
from app.schemas import CodeChunk
from app.services import database as db_svc
from app.services import ingestor as ing_mod
from app.services.embeddings import LocalEmbeddingService
from app.services.rag import RAGService
from app.services.vector_store import ChromaVectorStore


def _make_mock_embedder(dim: int = 4) -> LocalEmbeddingService:
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dim
    mock_st.encode.side_effect = lambda texts, **kwargs: np.full((len(texts), dim), 0.2, dtype=np.float32)
    return LocalEmbeddingService(model_instance=mock_st)


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/api/ingest", {"json": {"repo_url": "https://github.com/test/repo.git"}}),
        (
            "POST",
            "/api/ingest/upload",
            {
                "files": [("files", ("app.py", b"print(1)\n", "text/x-python"))],
                "data": {"relative_paths": ["app.py"]},
            },
        ),
        (
            "POST",
            "/api/ingest/upload/sessions",
            {"json": {"folder_name": "demo", "total_files": 1, "total_bytes": 10}},
        ),
        ("GET", "/api/ingest/upload/sessions/sess_missing", {}),
        ("DELETE", "/api/ingest/upload/sessions/sess_missing", {}),
        (
            "POST",
            "/api/ingest/upload/batch",
            {
                "files": [("files", ("app.py", b"print(1)\n", "text/x-python"))],
                "data": {"session_id": "sess_missing", "batch_index": "0", "relative_paths": ["app.py"]},
            },
        ),
        ("POST", "/api/ingest/upload/finalize", {"json": {"session_id": "sess_missing"}}),
        ("GET", "/api/ingest/repo_any/status", {}),
        ("POST", "/api/ingest/repo_any/cancel", {}),
        ("GET", "/api/repos/repo_any/analytics", {}),
        ("GET", "/api/repos/repo_any/graph", {}),
        ("GET", "/api/repos/repo_any/overview", {}),
        ("POST", "/api/analyze/impact", {"json": {"repo_id": "repo_any", "changed_files": ["a.py"]}}),
        ("GET", "/api/eval/metrics", {}),
        ("POST", "/api/eval/run", {"json": {"repo_id": "repo_any", "dataset": []}}),
        ("POST", "/api/analyze/review", {"json": {"repo_id": "repo_any"}}),
        ("POST", "/api/chat", {"json": {"repo_id": "repo_any", "question": "What does this do?"}}),
    ],
)
def test_all_17_workspace_endpoints_require_authentication(
    isolated_pg_test_db: str,
    method: str,
    path: str,
    kwargs: dict,
):
    client = TestClient(app)

    # Public probe endpoints remain accessible
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200

    # Missing Bearer token -> 401
    unauth_resp = client.request(method, path, **kwargs)
    assert unauth_resp.status_code == 401

    # Tampered / bogus Bearer token -> 401
    bad_resp = client.request(
        method,
        path,
        headers={"Authorization": "Bearer invalid.jwt.token"},
        **kwargs,
    )
    assert bad_resp.status_code == 401


def test_cross_user_uniform_404_repository_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
    isolated_pg_test_db: str,
):
    alice, _, alice_headers = create_test_user(
        email="alice_sec@example.com",
        owned_repos=["alice_repo_01"],
    )
    bob, _, bob_headers = create_test_user(email="bob_sec@example.com")

    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_iso", collection_name="test_iso")
    emb = _make_mock_embedder()
    chunks = [
        CodeChunk(
            chunk_id="a_c1",
            repo_id="alice_repo_01",
            file_path="app.py",
            language="Python",
            symbol_name="alice_fn",
            symbol_type="function",
            start_line=1,
            end_line=5,
            content="def alice_fn():\n    return 'secret_alice'\n",
        ),
        CodeChunk(
            chunk_id="leg_c1",
            repo_id="legacy_unowned_01",
            file_path="legacy.py",
            language="Python",
            symbol_name="legacy_fn",
            symbol_type="function",
            start_line=1,
            end_line=5,
            content="def legacy_fn():\n    return 'legacy'\n",
        ),
    ]
    vstore.upsert_chunks(chunks, [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]])

    monkeypatch.setattr("app.services.analytics.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.dependency_graph.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.project_understanding.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.impact_analysis.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.evaluator.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Alice function [Source 1]."))]
    )
    rag = RAGService(
        groq_client=mock_groq,
        groq_api_key="gsk_test",
        embedding_service=emb,
        vector_store=vstore,
    )
    monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: rag)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag)

    client = TestClient(app)

    # Sanity check: Alice accesses her own repo
    assert client.get("/api/repos/alice_repo_01/analytics", headers=alice_headers).status_code == 200
    assert client.get("/api/repos/alice_repo_01/graph", headers=alice_headers).status_code == 200
    assert client.get("/api/repos/alice_repo_01/overview", headers=alice_headers).status_code == 200
    assert client.post("/api/chat", json={"repo_id": "alice_repo_01", "question": "What is alice_fn?"}, headers=alice_headers).status_code == 200

    # Bob must get uniform 404 across Alice's repo, unowned legacy repo, and nonexistent repo
    for target_repo in ("alice_repo_01", "legacy_unowned_01", "missing_repo_99"):
        calls = [
            ("GET", f"/api/ingest/{target_repo}/status", {}),
            ("POST", f"/api/ingest/{target_repo}/cancel", {}),
            ("GET", f"/api/repos/{target_repo}/analytics", {}),
            ("GET", f"/api/repos/{target_repo}/graph", {}),
            ("GET", f"/api/repos/{target_repo}/overview", {}),
            ("POST", "/api/analyze/impact", {"json": {"repo_id": target_repo, "changed_files": ["app.py"]}}),
            ("GET", "/api/eval/metrics", {"params": {"repo_id": target_repo}}),
            ("POST", "/api/eval/run", {"json": {"repo_id": target_repo, "dataset": []}}),
            ("POST", "/api/analyze/review", {"json": {"repo_id": target_repo}}),
            ("POST", "/api/chat", {"json": {"repo_id": target_repo, "question": "Leak check?"}}),
        ]
        for method, url, kw in calls:
            resp = client.request(method, url, headers=bob_headers, **kw)
            assert resp.status_code == 404, f"{method} {url} ({target_repo}) returned {resp.status_code}"
            assert resp.json()["detail"] == f"Repository '{target_repo}' not found."


def test_upload_session_cross_user_isolation_and_postgres_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
    isolated_pg_test_db: str,
):
    alice, _, alice_headers = create_test_user(email="alice_up@example.com")
    bob, _, bob_headers = create_test_user(email="bob_up@example.com")

    staging_parent = tmp_path / "up_sec_staging"
    staging_parent.mkdir()
    real_mkdtemp = ing_mod.tempfile.mkdtemp
    monkeypatch.setattr(
        ing_mod.tempfile,
        "mkdtemp",
        lambda prefix="": real_mkdtemp(prefix=prefix, dir=str(staging_parent)),
    )

    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_up_sec", collection_name="test_up_sec")
    emb = _make_mock_embedder()
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)
    monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

    client = TestClient(app)
    s_resp = client.post(
        "/api/ingest/upload/sessions",
        json={"folder_name": "AliceApp", "total_files": 1, "total_bytes": 64},
        headers=alice_headers,
    )
    assert s_resp.status_code == 200
    sid = s_resp.json()["session_id"]

    # Bob cannot inspect, batch-upload, finalize, or delete Alice's upload session
    assert client.get(f"/api/ingest/upload/sessions/{sid}", headers=bob_headers).status_code == 404
    assert (
        client.post(
            "/api/ingest/upload/batch",
            files=[("files", ("evil.py", b"x=1\n", "text/x-python"))],
            data={"session_id": sid, "batch_index": "0", "relative_paths": ["evil.py"]},
            headers=bob_headers,
        ).status_code
        == 404
    )
    assert client.post("/api/ingest/upload/finalize", json={"session_id": sid}, headers=bob_headers).status_code == 404
    assert client.delete(f"/api/ingest/upload/sessions/{sid}", headers=bob_headers).status_code == 404

    # Alice's session remains intact and finalizable
    assert client.get(f"/api/ingest/upload/sessions/{sid}", headers=alice_headers).status_code == 200
    b_resp = client.post(
        "/api/ingest/upload/batch",
        files=[("files", ("main.py", b"def run():\n    return 1\n", "text/x-python"))],
        data={"session_id": sid, "batch_index": "0", "relative_paths": ["main.py"]},
        headers=alice_headers,
    )
    assert b_resp.status_code == 200

    fin_resp = client.post("/api/ingest/upload/finalize", json={"session_id": sid}, headers=alice_headers)
    assert fin_resp.status_code == 200
    repo_id = fin_resp.json()["repo_id"]

    # Verify DB row persisted immediately with queued/running/completed status and completes cleanly
    for _ in range(80):
        st = client.get(f"/api/ingest/{repo_id}/status", headers=alice_headers).json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert st["status"] == "completed"
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        proj = session.execute(
            select(db_svc.SavedProjectModel).where(db_svc.SavedProjectModel.repo_id == repo_id)
        ).scalar_one()
        assert proj.user_id == alice.id
        assert proj.source_mode == "local"
        assert proj.indexing_status == "completed"
        assert proj.files_processed == 1
        assert proj.indexed_chunks > 0
        assert proj.language_counts.get("Python") == 1


def test_github_url_per_user_isolation_no_repo_id_leak_and_cancel_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
    isolated_pg_test_db: str,
):
    alice, _, alice_headers = create_test_user(email="alice_ing@example.com")
    bob, _, bob_headers = create_test_user(email="bob_ing@example.com")

    sample_repo = tmp_path / "sample_gh"
    sample_repo.mkdir()
    (sample_repo / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    alice_gate = threading.Event()
    alice_started = threading.Event()

    def gated_clone(url: str, target_dir: Path):
        if not alice_started.is_set():
            alice_started.set()
            alice_gate.wait(timeout=3.0)
        shutil.copytree(sample_repo, target_dir)

    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_gh_iso", collection_name="test_gh_iso")
    emb = _make_mock_embedder()
    monkeypatch.setattr(ing_mod, "clone_repository", gated_clone)
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)
    monkeypatch.setattr("app.services.pipeline.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)

    client = TestClient(app)
    shared_url = "https://github.com/org/shared-project.git"

    repo_a = None
    repo_b = None
    try:
        r_a = client.post("/api/ingest", json={"repo_url": shared_url}, headers=alice_headers)
        assert r_a.status_code == 200
        repo_a = r_a.json()["repo_id"]
        assert alice_started.wait(timeout=3.0)

        # Same user duplicate submission still returns 409 with Alice's own repo_id
        r_a_dup = client.post("/api/ingest", json={"repo_url": shared_url}, headers=alice_headers)
        assert r_a_dup.status_code == 409
        assert repo_a in r_a_dup.json()["detail"]

        # Different user submitting same URL is isolated: no 409 conflict and no leakage of repo_a
        r_b = client.post("/api/ingest", json={"repo_url": shared_url}, headers=bob_headers)
        assert r_b.status_code == 200
        repo_b = r_b.json()["repo_id"]
        assert repo_b != repo_a
        assert repo_a not in r_b.text

        # Bob cannot view status of or cancel Alice's active ingestion
        assert client.get(f"/api/ingest/{repo_a}/status", headers=bob_headers).status_code == 404
        assert client.post(f"/api/ingest/{repo_a}/cancel", headers=bob_headers).status_code == 404
    finally:
        alice_gate.set()
        for rid, hdrs in ((repo_a, alice_headers), (repo_b, bob_headers)):
            if rid:
                for _ in range(80):
                    st = client.get(f"/api/ingest/{rid}/status", headers=hdrs).json()
                    if st["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)

    # Verify both users own their distinct rows in saved_projects
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        row_a = session.execute(
            select(db_svc.SavedProjectModel).where(db_svc.SavedProjectModel.repo_id == repo_a)
        ).scalar_one()
        row_b = session.execute(
            select(db_svc.SavedProjectModel).where(db_svc.SavedProjectModel.repo_id == repo_b)
        ).scalar_one()
        assert row_a.user_id == alice.id
        assert row_a.indexing_status == "completed"
        assert row_b.user_id == bob.id
        assert row_b.indexing_status == "completed"

    # Verify queued cancellation updates saved_projects.indexing_status = 'failed'
    block_gate = threading.Event()
    monkeypatch.setattr(ing_mod, "clone_repository", lambda url, td: block_gate.wait(timeout=2.0))
    blocker = client.post("/api/ingest", json={"repo_url": "https://github.com/org/blocker.git"}, headers=alice_headers)
    assert blocker.status_code == 200
    blocker_id = blocker.json()["repo_id"]
    queued = client.post("/api/ingest", json={"repo_url": "https://github.com/org/queued.git"}, headers=alice_headers)
    assert queued.status_code == 200
    queued_id = queued.json()["repo_id"]

    assert client.post(f"/api/ingest/{queued_id}/cancel", headers=alice_headers).status_code == 200
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        q_row = session.execute(
            select(db_svc.SavedProjectModel).where(db_svc.SavedProjectModel.repo_id == queued_id)
        ).scalar_one()
        assert q_row.indexing_status == "failed"

    block_gate.set()
    for rid in (blocker_id, queued_id):
        for _ in range(60):
            st = client.get(f"/api/ingest/{rid}/status", headers=alice_headers).json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)


def test_eval_run_validates_every_dataset_item_repo_id_independently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
):
    _, _, alice_headers = create_test_user(
        email="alice_eval@example.com",
        owned_repos=["alice_r1", "alice_r2"],
    )
    create_test_user(email="bob_eval@example.com", owned_repos=["bob_r1"])

    queried_repos: list[str] = []

    class _SpyVectorStore:
        collection_name = "spy_eval_col"

        def __init__(self, chunks_by_repo: dict[str, list[CodeChunk]]):
            self._data = chunks_by_repo

        def query(self, query_embedding, repo_id: str, top_k: int = 5):
            queried_repos.append(repo_id)
            return list(self._data.get(repo_id, []))[:top_k]

        def get_repo_chunks(self, repo_id: str):
            queried_repos.append(repo_id)
            return list(self._data.get(repo_id, []))

    store = _SpyVectorStore({
        "alice_r1": [
            CodeChunk(
                chunk_id="ar1", repo_id="alice_r1", file_path="a.py", language="Python",
                symbol_name="alpha", symbol_type="function", start_line=1, end_line=3, content="def alpha(): pass",
            )
        ],
        "alice_r2": [
            CodeChunk(
                chunk_id="ar2", repo_id="alice_r2", file_path="b.py", language="Python",
                symbol_name="beta", symbol_type="function", start_line=1, end_line=3, content="def beta(): pass",
            )
        ],
        "bob_r1": [
            CodeChunk(
                chunk_id="br1", repo_id="bob_r1", file_path="bob_secret.py", language="Python",
                symbol_name="secret", symbol_type="function", start_line=1, end_line=3, content="def secret(): pass",
            )
        ],
    })
    monkeypatch.setattr("app.services.evaluator.get_vector_store", lambda **kw: store)
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: _make_mock_embedder())

    client = TestClient(app)

    # Dataset mixing Alice's repo and Bob's repo MUST be rejected with 404 BEFORE any search executes
    cross_resp = client.post(
        "/api/eval/run",
        json={
            "repo_id": "alice_r1",
            "search_mode": "semantic",
            "dataset": [
                {"query": "alpha", "repo_id": "alice_r1", "relevant_files": ["a.py"]},
                {"query": "secret", "repo_id": "bob_r1", "relevant_files": ["bob_secret.py"]},
            ],
        },
        headers=alice_headers,
    )
    assert cross_resp.status_code == 404
    assert cross_resp.json()["detail"] == "Repository 'bob_r1' not found."
    assert queried_repos == []

    # Whitespace-only item.repo_id rejected with 400
    blank_item_resp = client.post(
        "/api/eval/run",
        json={
            "repo_id": "alice_r1",
            "search_mode": "semantic",
            "dataset": [{"query": "alpha", "repo_id": "   "}],
        },
        headers=alice_headers,
    )
    assert blank_item_resp.status_code == 400

    # Multiple repos BOTH owned by Alice succeed
    ok_resp = client.post(
        "/api/eval/run",
        json={
            "repo_id": "alice_r1",
            "search_mode": "semantic",
            "dataset": [
                {"query": "alpha", "repo_id": "alice_r1", "relevant_files": ["a.py"]},
                {"query": "beta", "repo_id": "alice_r2", "relevant_files": ["b.py"]},
            ],
        },
        headers=alice_headers,
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["summary"]["total_examples"] == 2
    assert set(queried_repos) == {"alice_r1", "alice_r2"}


def test_rag_chat_telemetry_user_id_and_privacy_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
):
    alice, _, alice_headers = create_test_user(email="alice_tel@example.com", owned_repos=["alice_tel_repo"])
    bob, _, bob_headers = create_test_user(email="bob_tel@example.com", owned_repos=["bob_tel_repo"])
    _, _, carol_headers = create_test_user(email="carol_tel@example.com")

    tpath = tmp_path / "isolated_telemetry.jsonl"
    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_tel", collection_name="test_tel")
    emb = _make_mock_embedder()
    vstore.upsert_chunks(
        [
            CodeChunk(
                chunk_id="tc_a1", repo_id="alice_tel_repo", file_path="alice_secret/auth.py", language="Python",
                symbol_name="alice_login", symbol_type="function", start_line=1, end_line=4, content="def alice_login(): pass",
            ),
            CodeChunk(
                chunk_id="tc_b1", repo_id="bob_tel_repo", file_path="bob_private/billing.py", language="Python",
                symbol_name="bob_pay", symbol_type="function", start_line=1, end_line=4, content="def bob_pay(): pass",
            ),
        ],
        [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]],
    )

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Handled via auth helper [Source 1]."))]
    )
    rag = RAGService(
        groq_client=mock_groq,
        groq_api_key="gsk_test_never_leak",
        embedding_service=emb,
        vector_store=vstore,
        telemetry_path=str(tpath),
    )
    monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: rag)
    monkeypatch.setattr("app.services.evaluator.get_telemetry_path", lambda p=None: tpath)

    client = TestClient(app)

    assert (
        client.post(
            "/api/chat",
            json={"repo_id": "alice_tel_repo", "question": "Explain alice_login"},
            headers=alice_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/chat",
            json={"repo_id": "bob_tel_repo", "question": "Explain bob_pay"},
            headers=bob_headers,
        ).status_code
        == 200
    )

    # Confirm telemetry file persisted per-user user_id without source/secret leaks
    lines = [json.loads(line) for line in tpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["user_id"] == alice.id
    assert lines[0]["repo_id"] == "alice_tel_repo"
    assert lines[1]["user_id"] == bob.id
    assert lines[1]["repo_id"] == "bob_tel_repo"

    # Inject a legacy unowned record + forged wrong-user record into JSONL to verify filtering
    with tpath.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"repo_id": "unowned_legacy_repo", "user_id": None, "retrieved_file_paths": ["legacy.py"]}) + "\n")
        fh.write(json.dumps({"repo_id": "alice_tel_repo", "user_id": bob.id, "retrieved_file_paths": ["forged.py"]}) + "\n")

    # Alice sees ONLY her own repository telemetry
    alice_metrics = client.get("/api/eval/metrics", headers=alice_headers)
    assert alice_metrics.status_code == 200
    adata = alice_metrics.json()
    assert adata["total_queries"] == 1
    assert len(adata["recent_records"]) == 1
    assert adata["recent_records"][0]["repo_id"] == "alice_tel_repo"
    assert "bob_tel_repo" not in alice_metrics.text
    assert "bob_private/billing.py" not in alice_metrics.text
    assert "unowned_legacy_repo" not in alice_metrics.text
    assert "forged.py" not in alice_metrics.text

    # Bob sees ONLY his own repository telemetry
    bob_metrics = client.get("/api/eval/metrics", headers=bob_headers)
    assert bob_metrics.status_code == 200
    bdata = bob_metrics.json()
    assert bdata["total_queries"] == 1
    assert bdata["recent_records"][0]["repo_id"] == "bob_tel_repo"
    assert "alice_tel_repo" not in bob_metrics.text
    assert "alice_secret/auth.py" not in bob_metrics.text

    # Carol owns zero repos -> zero telemetry records returned
    carol_metrics = client.get("/api/eval/metrics", headers=carol_headers)
    assert carol_metrics.status_code == 200
    assert carol_metrics.json()["total_queries"] == 0
    assert carol_metrics.json()["recent_records"] == []

    # Bob querying Alice's repo_id explicitly returns uniform 404
    assert client.get("/api/eval/metrics", params={"repo_id": "alice_tel_repo"}, headers=bob_headers).status_code == 404


def test_legacy_repository_claim_workflow_and_anti_hijacking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_test_user,
    isolated_pg_test_db: str,
):
    alice, _, alice_headers = create_test_user(
        email="alice_claim_api@example.com",
        owned_repos=["alice_owned_repo"],
    )
    bob, _, bob_headers = create_test_user(email="bob_claim_api@example.com")

    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_claim_api", collection_name="test_claim_api")
    emb = _make_mock_embedder()
    vstore.upsert_chunks(
        [
            CodeChunk(
                chunk_id="cl_1",
                repo_id="legacy_unowned_repo",
                file_path="src/app.py",
                language="Python",
                symbol_name="create_app",
                symbol_type="function",
                start_line=1,
                end_line=8,
                content="def create_app():\n    return 'legacy'\n",
            ),
            CodeChunk(
                chunk_id="cl_2",
                repo_id="legacy_unowned_repo",
                file_path="README.md",
                language="Markdown",
                symbol_name=None,
                symbol_type="block",
                start_line=1,
                end_line=4,
                content="# Legacy Project\nDocumentation\n",
            ),
            CodeChunk(
                chunk_id="al_1",
                repo_id="alice_owned_repo",
                file_path="secret.py",
                language="Python",
                symbol_name="secret_fn",
                symbol_type="function",
                start_line=1,
                end_line=3,
                content="def secret_fn():\n    return 'hidden'\n",
            ),
        ],
        [[0.2, 0.2, 0.2, 0.2]] * 3,
    )

    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.analytics.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.dependency_graph.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.project_understanding.get_vector_store", lambda **kw: vstore)
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: emb)

    client = TestClient(app)

    # 1. Unauthenticated claim attempt rejected with 401
    assert client.post("/api/repos/legacy_unowned_repo/claim").status_code == 401

    # 2. Blank repo_id rejected with 400
    assert client.post("/api/repos/%20%20/claim", headers=alice_headers).status_code == 400

    # 3. Unowned legacy repo is inaccessible before claiming (fail-closed 404)
    assert client.get("/api/repos/legacy_unowned_repo/analytics", headers=alice_headers).status_code == 404

    # 4. Claiming nonexistent repo returns uniform 404
    missing_resp = client.post("/api/repos/does_not_exist_chroma/claim", headers=alice_headers)
    assert missing_resp.status_code == 404
    assert missing_resp.json()["detail"] == "Legacy repository 'does_not_exist_chroma' was not found."

    # 5. Claiming existing unowned ChromaDB repo succeeds cleanly without altering ChromaDB data
    claim_resp = client.post(
        "/api/repos/legacy_unowned_repo/claim",
        json={"display_name": "Legacy App"},
        headers=alice_headers,
    )
    assert claim_resp.status_code == 200
    cdata = claim_resp.json()
    assert cdata["repo_id"] == "legacy_unowned_repo"
    assert cdata["display_name"] == "Legacy App"
    assert cdata["source_mode"] == "legacy"
    assert cdata["files_processed"] == 2
    assert cdata["indexed_chunks"] == 2
    assert cdata["language_counts"] == {"Python": 1, "Markdown": 1}
    assert vstore.count("legacy_unowned_repo") == 2

    # Owner now has full access to claimed repo
    analytics_resp = client.get("/api/repos/legacy_unowned_repo/analytics", headers=alice_headers)
    assert analytics_resp.status_code == 200
    assert analytics_resp.json()["summary"]["total_indexed_chunks"] == 2

    # 6. Re-claiming by the same owner returns 409 Conflict
    self_dup = client.post("/api/repos/legacy_unowned_repo/claim", headers=alice_headers)
    assert self_dup.status_code == 409

    # 7. Cross-user hijack attempts fail with uniform 404 (no existence or owner leak)
    bob_hijack_legacy = client.post("/api/repos/legacy_unowned_repo/claim", headers=bob_headers)
    assert bob_hijack_legacy.status_code == 404
    assert bob_hijack_legacy.json()["detail"] == "Legacy repository 'legacy_unowned_repo' was not found."

    bob_hijack_owned = client.post("/api/repos/alice_owned_repo/claim", headers=bob_headers)
    assert bob_hijack_owned.status_code == 404
    assert bob_hijack_owned.json()["detail"] == "Legacy repository 'alice_owned_repo' was not found."

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        owner_row = session.execute(
            select(db_svc.SavedProjectModel).where(db_svc.SavedProjectModel.repo_id == "legacy_unowned_repo")
        ).scalar_one()
        assert owner_row.user_id == alice.id
