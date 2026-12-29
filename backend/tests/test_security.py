"""Tests for HTTP security middleware, rate limiting, ingestion limits, and error sanitization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
import threading
import time
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app import config as app_config
from app import security as app_security
from app.main import app
from app.security import SlidingWindowRateLimiter, get_rate_limiter, validate_api_token
from app.services import ingestor as ing_mod


def test_sliding_window_rate_limiter_bounds_and_reset():
    limiter = SlidingWindowRateLimiter(max_keys=16)

    for i in range(3):
        allowed, retry_after = limiter.check("chat", "1.2.3.4", limit=3, window_seconds=60)
        assert allowed is True
        assert retry_after == 0

    blocked, retry_after = limiter.check("chat", "1.2.3.4", limit=3, window_seconds=60)
    assert blocked is False
    assert 1 <= retry_after <= 60

    # Different client IP or scope remains independent
    ok_other, _ = limiter.check("chat", "5.6.7.8", limit=3, window_seconds=60)
    assert ok_other is True

    limiter.reset()
    ok_reset, _ = limiter.check("chat", "1.2.3.4", limit=3, window_seconds=60)
    assert ok_reset is True


def test_middleware_enforces_request_body_size_limit(monkeypatch):
    monkeypatch.setattr(
        "app.security.settings",
        replace(app_security.settings, max_request_body_bytes=1024, rate_limit_enabled=False, api_access_token=""),
    )

    client = TestClient(app)
    oversized_question = "x" * 2048
    resp = client.post(
        "/api/chat",
        json={"repo_id": "demo", "question": oversized_question},
    )
    assert resp.status_code == 413
    assert "exceeds maximum allowed size" in resp.json()["detail"]


def test_middleware_per_ip_rate_limiting_and_cors_headers(monkeypatch, create_test_user):
    _, _, auth_headers = create_test_user(owned_repos=["r1"])
    limiter = get_rate_limiter()
    limiter.reset()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            app_security.settings,
            rate_limit_enabled=True,
            chat_rate_limit_per_minute=2,
            ingest_rate_limit_per_hour=1,
            analysis_rate_limit_per_minute=2,
            api_access_token="",
        ),
    )

    # Mock RAG service so /api/chat returns 200 without external API calls
    fake_rag = MagicMock()
    fake_rag.answer_question.return_value = {
        "answer": "ok",
        "citations": [],
        "retrieved_chunks_count": 0,
        "repo_id": "r1",
    }
    monkeypatch.setattr("app.routers.chat.get_rag_service", lambda: fake_rag)

    client = TestClient(app)
    headers = {
        "X-Forwarded-For": "203.0.113.10",
        "Origin": "http://localhost:5174",
        **auth_headers,
    }

    assert client.post("/api/chat", json={"repo_id": "r1", "question": "hi 1"}, headers=headers).status_code == 200
    assert client.post("/api/chat", json={"repo_id": "r1", "question": "hi 2"}, headers=headers).status_code == 200

    blocked = client.post("/api/chat", json={"repo_id": "r1", "question": "hi 3"}, headers=headers)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1
    # Outer CORSMiddleware must still attach CORS headers on rejected responses
    assert blocked.headers.get("access-control-allow-origin") == "http://localhost:5174"

    # /health always stays open even when rate limit is hit
    assert client.get("/health", headers=headers).status_code == 200
    limiter.reset()


def test_middleware_optional_api_access_token_guard(monkeypatch, create_test_user):
    _, user_jwt, _ = create_test_user()
    monkeypatch.setattr(
        "app.security.settings",
        replace(app_security.settings, api_access_token="top_secret_operator_token", rate_limit_enabled=False),
    )
    monkeypatch.setattr("app.routers.ingest.load_telemetry_metrics", lambda **kw: {
        "repository_id": kw.get("repo_id"),
        "total_queries": 0,
        "avg_retrieval_latency_ms": 0.0,
        "avg_total_latency_ms": 0.0,
        "avg_citation_coverage": 0.0,
        "cited_answer_rate": 0.0,
        "insufficient_evidence_rate": 0.0,
        "search_mode_breakdown": {},
        "recent_records": [],
    })

    client = TestClient(app)
    # /health stays open for Railway probes
    assert client.get("/health").status_code == 200
    # Missing or wrong operator token returns 401
    assert client.get("/api/eval/metrics").status_code == 401
    assert client.get("/api/eval/metrics", headers={"X-API-Key": "wrong"}).status_code == 401
    # Operator X-API-Key alone cannot bypass per-user JWT on protected workspace routes
    assert client.get("/api/eval/metrics", headers={"X-API-Key": "top_secret_operator_token"}).status_code == 401
    assert (
        client.get("/api/eval/metrics", headers={"Authorization": "Bearer top_secret_operator_token"}).status_code
        == 401
    )
    # Valid X-API-Key + valid user JWT succeeds
    assert (
        client.get(
            "/api/eval/metrics",
            headers={
                "X-API-Key": "top_secret_operator_token",
                "Authorization": f"Bearer {user_jwt}",
            },
        ).status_code
        == 200
    )
    assert validate_api_token([(b"authorization", b"Bearer top_secret_operator_token")], "top_secret_operator_token") is True


def test_ingest_repo_enforces_disk_files_and_chunk_limits(tmp_path: Path, monkeypatch):
    sample_repo = tmp_path / "big_repo"
    sample_repo.mkdir()
    (sample_repo / "a.py").write_text("def a():\n    return 1\n" * 5, encoding="utf-8")
    (sample_repo / "b.py").write_text("def b():\n    return 2\n" * 5, encoding="utf-8")
    (sample_repo / "c.py").write_text("def c():\n    return 3\n" * 5, encoding="utf-8")

    monkeypatch.setattr(
        ing_mod,
        "clone_repository",
        lambda url, target_dir: shutil.copytree(sample_repo, target_dir),
    )

    # 1. Disk size limit
    s_disk = ing_mod.ingest_repository(
        "https://github.com/test/disk_limit.git",
        auto_index=False,
        max_repo_disk_bytes=50,
    )
    assert s_disk.status == "failed"
    assert "exceeds maximum allowed limit" in (s_disk.error or "")

    # 2. Max processed files limit
    s_files = ing_mod.ingest_repository(
        "https://github.com/test/files_limit.git",
        auto_index=False,
        max_repo_disk_bytes=10_000_000,
        max_files=2,
    )
    assert s_files.status == "failed"
    assert "file limit" in (s_files.error or "")

    # 3. Max chunks limit
    s_chunks = ing_mod.ingest_repository(
        "https://github.com/test/chunks_limit.git",
        auto_index=True,
        max_repo_disk_bytes=10_000_000,
        max_files=100,
        max_chunks=2,
    )
    assert s_chunks.status == "failed"
    assert "chunks" in (s_chunks.error or "")


def test_ingest_queue_capacity_returns_429(monkeypatch, create_test_user):
    _, _, headers = create_test_user()
    gate = threading.Event()
    monkeypatch.setattr(
        ing_mod,
        "clone_repository",
        lambda url, target_dir: (gate.wait(timeout=2.0), (_ for _ in ()).throw(RuntimeError("cancelled")))[1],
    )
    monkeypatch.setattr("app.config.settings", replace(app_config.settings, max_queued_ingestion_jobs=1))

    client = TestClient(app)
    repo_id = None
    try:
        r1 = client.post("/api/ingest", json={"repo_url": "https://github.com/test/cap_one.git"}, headers=headers)
        assert r1.status_code == 200
        repo_id = r1.json()["repo_id"]

        r2 = client.post("/api/ingest", json={"repo_url": "https://github.com/test/cap_two.git"}, headers=headers)
        assert r2.status_code == 429
        assert "queue is currently full" in r2.json()["detail"].lower()
    finally:
        gate.set()
        if repo_id:
            for _ in range(80):
                st = ing_mod.get_ingestion_status(repo_id)
                if st is not None and st.status in ("completed", "failed"):
                    break
                time.sleep(0.05)


def test_ingest_router_sanitizes_unexpected_500_errors(monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["demo"])
    secret_err = RuntimeError("/secret/local/path failure with api_key=gsk_SecretLeakToken1234567890")
    monkeypatch.setattr("app.routers.ingest.schedule_ingestion", lambda url, auto_index=True, **kw: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.compute_repository_analytics", lambda repo_id: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.build_dependency_graph", lambda repo_id: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.analyze_change_impact", lambda **kw: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.load_telemetry_metrics", lambda **kw: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.run_retrieval_evaluation", lambda **kw: (_ for _ in ()).throw(secret_err))

    client = TestClient(app)
    responses = [
        client.post("/api/ingest", json={"repo_url": "https://github.com/test/ok.git"}, headers=headers),
        client.get("/api/repos/demo/analytics", headers=headers),
        client.get("/api/repos/demo/graph", headers=headers),
        client.post("/api/analyze/impact", json={"repo_id": "demo", "changed_files": ["a.py"]}, headers=headers),
        client.get("/api/eval/metrics", headers=headers),
        client.post("/api/eval/run", json={"repo_id": "demo", "dataset": [{"query": "q"}]}, headers=headers),
    ]
    for resp in responses:
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert "gsk_Secret" not in detail
        assert "/secret/local/path" not in detail
        assert "Please try again later" in detail


def test_middleware_separates_json_and_upload_body_size_limits(tmp_path: Path, monkeypatch, create_test_user):
    from app.schemas import IngestionSummary

    _, _, headers = create_test_user()
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            app_security.settings,
            max_request_body_bytes=1024,
            max_upload_body_bytes=4096,
            rate_limit_enabled=False,
            api_access_token="",
        ),
    )

    dummy_tmp = tmp_path / "staged"
    dummy_repo = dummy_tmp / "repo"
    dummy_repo.mkdir(parents=True)
    monkeypatch.setattr(
        "app.routers.ingest.stage_uploaded_directory",
        lambda items: (dummy_tmp, dummy_repo, 0),
    )
    monkeypatch.setattr(
        "app.routers.ingest.schedule_local_upload_ingestion",
        lambda **kw: IngestionSummary(
            repo_id="upload123456",
            repo_url="local://demo",
            status="queued",
            ingestion_status="queued",
            indexing_status="pending",
        ),
    )

    client = TestClient(app)

    # JSON routes continue enforcing max_request_body_bytes (1024 bytes)
    json_over = client.post("/api/chat", json={"repo_id": "demo", "question": "x" * 1200}, headers=headers)
    assert json_over.status_code == 413

    # Upload route permits payloads larger than 1024 bytes up to max_upload_body_bytes (4096 bytes)
    medium_content = ("x = 1\n" * 300).encode("utf-8")  # ~1800 bytes (> 1024 and < 4096)
    upload_ok = client.post(
        "/api/ingest/upload",
        files=[("files", ("app.py", medium_content, "text/x-python"))],
        data={"relative_paths": ["app.py"]},
        headers=headers,
    )
    assert upload_ok.status_code == 200

    # Upload route still rejects payloads exceeding max_upload_body_bytes (4096 bytes)
    oversized_content = ("x = 1\n" * 900).encode("utf-8")  # ~5400 bytes > 4096
    upload_over = client.post(
        "/api/ingest/upload",
        files=[("files", ("huge.py", oversized_content, "text/x-python"))],
        data={"relative_paths": ["huge.py"]},
        headers=headers,
    )
    assert upload_over.status_code == 413
    assert "exceeds maximum allowed size" in upload_over.json()["detail"]


def test_middleware_rate_limits_upload_endpoint_under_ingest_rule(tmp_path: Path, monkeypatch, create_test_user):
    from app.schemas import IngestionSummary

    _, _, auth_headers = create_test_user()
    limiter = get_rate_limiter()
    limiter.reset()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            app_security.settings,
            rate_limit_enabled=True,
            ingest_rate_limit_per_hour=1,
            api_access_token="",
        ),
    )

    dummy_tmp = tmp_path / "rl_staged"
    dummy_repo = dummy_tmp / "repo"
    dummy_repo.mkdir(parents=True)
    monkeypatch.setattr(
        "app.routers.ingest.stage_uploaded_directory",
        lambda items: (dummy_tmp, dummy_repo, 0),
    )
    monkeypatch.setattr(
        "app.routers.ingest.schedule_local_upload_ingestion",
        lambda **kw: IngestionSummary(
            repo_id="rlupload1234",
            repo_url="local://demo",
            status="queued",
            ingestion_status="queued",
            indexing_status="pending",
        ),
    )

    client = TestClient(app)
    headers = {"X-Forwarded-For": "203.0.113.55", "Origin": "http://localhost:5174", **auth_headers}
    try:
        first = client.post(
            "/api/ingest/upload",
            files=[("files", ("a.py", b"x = 1\n", "text/x-python"))],
            data={"relative_paths": ["a.py"]},
            headers=headers,
        )
        assert first.status_code == 200

        second = client.post(
            "/api/ingest/upload",
            files=[("files", ("a.py", b"x = 1\n", "text/x-python"))],
            data={"relative_paths": ["a.py"]},
            headers=headers,
        )
        assert second.status_code == 429
        assert int(second.headers["retry-after"]) >= 1
    finally:
        limiter.reset()


def test_upload_router_sanitizes_unexpected_500_errors(tmp_path: Path, monkeypatch, create_test_user):
    _, _, headers = create_test_user()
    secret_err = RuntimeError("/secret/local/path failure with api_key=gsk_SecretLeakToken1234567890")
    dummy_tmp = tmp_path / "err_staged"
    dummy_repo = dummy_tmp / "repo"
    dummy_repo.mkdir(parents=True)
    monkeypatch.setattr(
        "app.routers.ingest.stage_uploaded_directory",
        lambda items: (dummy_tmp, dummy_repo, 0),
    )
    monkeypatch.setattr(
        "app.routers.ingest.schedule_local_upload_ingestion",
        lambda **kw: (_ for _ in ()).throw(secret_err),
    )

    client = TestClient(app)
    resp = client.post(
        "/api/ingest/upload",
        files=[("files", ("a.py", b"x = 1\n", "text/x-python"))],
        data={"relative_paths": ["a.py"]},
        headers=headers,
    )
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "gsk_Secret" not in detail
    assert "/secret/local/path" not in detail
    assert "Please try again later" in detail


def test_middleware_separates_batch_upload_limits_and_ingest_rate_limit(tmp_path: Path, monkeypatch, create_test_user):
    from app.schemas import IngestionSummary, UploadBatchResponse, UploadSessionResponse

    _, _, auth_headers = create_test_user()
    limiter = get_rate_limiter()
    limiter.reset()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            app_security.settings,
            max_request_body_bytes=1024,
            upload_batch_max_bytes=4096,
            rate_limit_enabled=True,
            ingest_rate_limit_per_hour=2,
            api_access_token="",
        ),
    )

    monkeypatch.setattr(
        "app.routers.ingest.create_upload_session",
        lambda **kw: UploadSessionResponse(
            session_id="sess1234",
            folder_name="demo",
            expected_total_files=2,
            expected_total_bytes=100,
            max_batch_files=100,
            max_batch_bytes=4096,
            max_total_files=1000,
            max_total_bytes=100000,
            created_at="2026-01-01T00:00:00Z",
            expires_at="2026-01-01T01:00:00Z",
        ),
    )
    monkeypatch.setattr(
        "app.routers.ingest.stage_upload_batch",
        lambda **kw: UploadBatchResponse(
            session_id="sess1234",
            batch_index=kw["batch_index"],
            batch_files_received=1,
            batch_files_staged=1,
            batch_files_ignored=0,
            batch_bytes_received=50,
            uploaded_files_count=1,
            staged_files_count=1,
            ignored_files_count=0,
            uploaded_bytes=50,
        ),
    )
    monkeypatch.setattr(
        "app.routers.ingest.finalize_upload_session",
        lambda sid, **kw: IngestionSummary(
            repo_id="batchrepo123",
            repo_url="local://demo",
            status="queued",
            ingestion_status="queued",
            indexing_status="pending",
        ),
    )

    client = TestClient(app)
    headers = {"X-Forwarded-For": "198.51.100.77", "Origin": "http://localhost:5174", **auth_headers}
    try:
        # 1. Create session uses ingest slot 1 of 2
        s_resp = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "demo", "total_files": 2, "total_bytes": 100},
            headers=headers,
        )
        assert s_resp.status_code == 200

        # 2. Multiple upload batches MUST NOT consume hourly ingest rate limit slots
        for idx in range(5):
            b_resp = client.post(
                "/api/ingest/upload/batch",
                files=[("files", ("a.py", b"x = 1\n" * 300, "text/x-python"))],
                data={"session_id": "sess1234", "batch_index": str(idx), "relative_paths": ["a.py"]},
                headers=headers,
            )
            assert b_resp.status_code == 200

        # 3. Finalize uses ingest slot 2 of 2
        f_resp = client.post(
            "/api/ingest/upload/finalize",
            json={"session_id": "sess1234"},
            headers=headers,
        )
        assert f_resp.status_code == 200

        # 4. Next session creation hits 429 ingest limit
        blocked = client.post(
            "/api/ingest/upload/sessions",
            json={"folder_name": "demo2", "total_files": 1, "total_bytes": 10},
            headers=headers,
        )
        assert blocked.status_code == 429
    finally:
        limiter.reset()


def test_middleware_rate_limits_auth_endpoints_per_ip(
    monkeypatch,
    isolated_pg_test_db: str,
    create_test_user,
):
    _, user_jwt, auth_headers = create_test_user(email="ratelimit_user@example.com")
    limiter = get_rate_limiter()
    limiter.reset()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            app_security.settings,
            rate_limit_enabled=True,
            auth_login_rate_limit_per_minute=2,
            auth_signup_rate_limit_per_hour=1,
            auth_forgot_password_rate_limit_per_hour=1,
            auth_reset_password_rate_limit_per_hour=1,
            api_access_token="",
        ),
    )

    client = TestClient(app)
    attacker_headers = {"X-Forwarded-For": "198.51.100.99", "Origin": "http://localhost:5174"}
    other_ip_headers = {"X-Forwarded-For": "198.51.100.100", "Origin": "http://localhost:5174"}

    try:
        # 1. POST /api/auth/login rate limit (2/min)
        for _ in range(2):
            r = client.post(
                "/api/auth/login",
                json={"email": "ratelimit_user@example.com", "password": "WrongPassword!99"},
                headers=attacker_headers,
            )
            assert r.status_code == 401
        login_blocked = client.post(
            "/api/auth/login",
            json={"email": "ratelimit_user@example.com", "password": "WrongPassword!99"},
            headers=attacker_headers,
        )
        assert login_blocked.status_code == 429
        assert int(login_blocked.headers["retry-after"]) >= 1
        assert login_blocked.headers.get("access-control-allow-origin") == "http://localhost:5174"

        # GET /api/auth/me and different client IPs remain unaffected by login throttle
        assert (
            client.get("/api/auth/me", headers={"X-Forwarded-For": "198.51.100.99", **auth_headers}).status_code
            == 200
        )
        assert (
            client.post(
                "/api/auth/login",
                json={"email": "ratelimit_user@example.com", "password": "StrongPass!123"},
                headers=other_ip_headers,
            ).status_code
            == 200
        )

        # 2. POST /api/auth/signup rate limit (1/hour)
        s1 = client.post(
            "/api/auth/signup",
            json={"email": "rl_signup1@example.com", "password": "StrongPassword!123", "full_name": "Signup One"},
            headers=attacker_headers,
        )
        assert s1.status_code == 201
        s2 = client.post(
            "/api/auth/signup",
            json={"email": "rl_signup2@example.com", "password": "StrongPassword!123", "full_name": "Signup Two"},
            headers=attacker_headers,
        )
        assert s2.status_code == 429
        assert int(s2.headers["retry-after"]) >= 1
        assert s2.headers.get("access-control-allow-origin") == "http://localhost:5174"

        # 3. POST /api/auth/forgot-password rate limit (1/hour)
        f1 = client.post(
            "/api/auth/forgot-password",
            json={"email": "ratelimit_user@example.com"},
            headers=attacker_headers,
        )
        assert f1.status_code == 200
        f2 = client.post(
            "/api/auth/forgot-password",
            json={"email": "ratelimit_user@example.com"},
            headers=attacker_headers,
        )
        assert f2.status_code == 429
        assert int(f2.headers["retry-after"]) >= 1
        assert f2.headers.get("access-control-allow-origin") == "http://localhost:5174"

        # 4. POST /api/auth/reset-password rate limit (1/hour)
        rp1 = client.post(
            "/api/auth/reset-password",
            json={"token": "invalid-reset-token-attempt-1", "new_password": "NewStrongPassword!123"},
            headers=attacker_headers,
        )
        assert rp1.status_code == 400
        rp2 = client.post(
            "/api/auth/reset-password",
            json={"token": "invalid-reset-token-attempt-2", "new_password": "NewStrongPassword!123"},
            headers=attacker_headers,
        )
        assert rp2.status_code == 429
        assert int(rp2.headers["retry-after"]) >= 1
        assert rp2.headers.get("access-control-allow-origin") == "http://localhost:5174"
        assert user_jwt
    finally:
        limiter.reset()
