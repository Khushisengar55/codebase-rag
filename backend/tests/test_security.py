"""Tests for HTTP security middleware, rate limiting, ingestion limits, and error sanitization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
import threading
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.main import app
from app.security import SlidingWindowRateLimiter, get_rate_limiter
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
        replace(settings, max_request_body_bytes=1024, rate_limit_enabled=False, api_access_token=""),
    )

    client = TestClient(app)
    oversized_question = "x" * 2048
    resp = client.post(
        "/api/chat",
        json={"repo_id": "demo", "question": oversized_question},
    )
    assert resp.status_code == 413
    assert "exceeds maximum allowed size" in resp.json()["detail"]


def test_middleware_per_ip_rate_limiting_and_cors_headers(monkeypatch):
    limiter = get_rate_limiter()
    limiter.reset()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "app.security.settings",
        replace(
            settings,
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
    headers = {"X-Forwarded-For": "203.0.113.10", "Origin": "http://localhost:5174"}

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


def test_middleware_optional_api_access_token_guard(monkeypatch):
    monkeypatch.setattr(
        "app.security.settings",
        replace(settings, api_access_token="top_secret_operator_token", rate_limit_enabled=False),
    )
    monkeypatch.setattr("app.routers.ingest.load_telemetry_metrics", lambda repo_id=None: {
        "repository_id": repo_id,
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
    # Missing or wrong token returns 401
    assert client.get("/api/eval/metrics").status_code == 401
    assert client.get("/api/eval/metrics", headers={"X-API-Key": "wrong"}).status_code == 401
    # Valid X-API-Key or Bearer token succeeds
    assert client.get("/api/eval/metrics", headers={"X-API-Key": "top_secret_operator_token"}).status_code == 200
    assert (
        client.get("/api/eval/metrics", headers={"Authorization": "Bearer top_secret_operator_token"}).status_code
        == 200
    )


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


def test_ingest_queue_capacity_returns_429(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(
        ing_mod,
        "clone_repository",
        lambda url, target_dir: (gate.wait(timeout=2.0), (_ for _ in ()).throw(RuntimeError("cancelled")))[1],
    )
    monkeypatch.setattr("app.config.settings", replace(settings, max_queued_ingestion_jobs=1))

    client = TestClient(app)
    try:
        r1 = client.post("/api/ingest", json={"repo_url": "https://github.com/test/cap_one.git"})
        assert r1.status_code == 200

        r2 = client.post("/api/ingest", json={"repo_url": "https://github.com/test/cap_two.git"})
        assert r2.status_code == 429
        assert "queue is currently full" in r2.json()["detail"].lower()
    finally:
        gate.set()


def test_ingest_router_sanitizes_unexpected_500_errors(monkeypatch):
    secret_err = RuntimeError("/secret/local/path failure with api_key=gsk_SecretLeakToken1234567890")
    monkeypatch.setattr("app.routers.ingest.schedule_ingestion", lambda url, auto_index=True: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.compute_repository_analytics", lambda repo_id: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.build_dependency_graph", lambda repo_id: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.analyze_change_impact", lambda **kw: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.load_telemetry_metrics", lambda repo_id=None: (_ for _ in ()).throw(secret_err))
    monkeypatch.setattr("app.routers.ingest.run_retrieval_evaluation", lambda **kw: (_ for _ in ()).throw(secret_err))

    client = TestClient(app)
    responses = [
        client.post("/api/ingest", json={"repo_url": "https://github.com/test/ok.git"}),
        client.get("/api/repos/demo/analytics"),
        client.get("/api/repos/demo/graph"),
        client.post("/api/analyze/impact", json={"repo_id": "demo", "changed_files": ["a.py"]}),
        client.get("/api/eval/metrics"),
        client.post("/api/eval/run", json={"repo_id": "demo", "dataset": [{"query": "q"}]}),
    ]
    for resp in responses:
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert "gsk_Secret" not in detail
        assert "/secret/local/path" not in detail
        assert "Please try again later" in detail
