"""Unit and API tests for the AI Code Review Engine."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import RetrievedChunk
from app.services.code_review import run_code_review
from app.services.rag import RAGService


class _FakeVectorStore:
    collection_name = "review_test_col"

    def __init__(self, chunks_by_repo: dict[str, list[RetrievedChunk]]):
        self._data = chunks_by_repo

    def count(self, repo_id: str | None = None) -> int:
        return len(self._data.get(repo_id or "", []))

    def get_repo_chunks(self, repo_id: str) -> list[RetrievedChunk]:
        return list(self._data.get(repo_id, []))

    def query(self, query_embedding, repo_id: str, top_k: int = 5):
        return list(self._data.get(repo_id, []))[:top_k]


def _chunk(
    chunk_id: str,
    repo_id: str,
    file_path: str,
    content: str,
    start_line: int = 10,
    end_line: int = 25,
    symbol_name: str | None = "fn",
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
        distance=0.1,
    )


def _mock_groq_with_json(payload: dict | str) -> MagicMock:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )
    return mock_client


def test_valid_structured_findings_multiple_severities_and_citations():
    chunks = [
        _chunk("c1", "r1", "auth.py", "def login(pw):\n    if pw == 'hardcoded': return True", 1, 10, "login"),
        _chunk("c2", "r1", "db.py", "def load_all():\n    for i in range(100): query()", 20, 35, "load_all"),
    ]
    store = _FakeVectorStore({"r1": chunks})
    groq_payload = {
        "insufficient_evidence": False,
        "findings": [
            {
                "source_index": 1,
                "category": "security_vulnerabilities",
                "severity": "critical",
                "confidence": "confirmed",
                "title": "Hardcoded credential check",
                "description": "Compares password against a hardcoded literal.",
                "file_path": "auth.py",
                "start_line": 2,
                "end_line": 2,
                "code_evidence": "if pw == 'hardcoded': return True",
                "explanation": "Hardcoded secrets can be extracted from source.",
                "recommended_remediation": "Use hashed credentials from secure storage.",
            },
            {
                "source_index": 2,
                "category": "performance_issues",
                "severity": "medium",
                "confidence": "likely",
                "title": "N+1 query loop",
                "description": "Executes query() inside loop.",
                "file_path": "db.py",
                "start_line": 21,
                "end_line": 21,
                "code_evidence": "for i in range(100): query()",
                "explanation": "Repeated DB calls add latency.",
                "recommended_remediation": "Batch the query outside the loop.",
            },
        ],
    }
    rag = RAGService(
        groq_client=_mock_groq_with_json(groq_payload),
        groq_api_key="gsk_test",
        vector_store=store,
    )

    res = run_code_review("r1", rag_service=rag, vector_store=store)
    assert res.repository_id == "r1"
    assert res.review_scope == "full_repository"
    assert res.insufficient_evidence is False
    assert len(res.findings) == 2
    assert res.severity_summary == {"critical": 1, "medium": 1}
    assert res.category_summary == {"security_vulnerabilities": 1, "performance_issues": 1}
    assert res.findings[0].citation.chunk_id == "c1"
    assert res.findings[0].citation.file_path == "auth.py"
    assert res.findings[1].start_line == 21


def test_rejects_fabricated_paths_and_clamps_invalid_lines():
    chunks = [
        _chunk("c1", "r1", "app.py", "def run():\n    eval(user_input)", 10, 20, "run"),
    ]
    store = _FakeVectorStore({"r1": chunks})
    groq_payload = {
        "insufficient_evidence": False,
        "findings": [
            {
                "source_index": 1,
                "category": "security_vulnerabilities",
                "severity": "high",
                "title": "Fabricated file",
                "description": "Bad path",
                "file_path": "nonexistent/hacked.py",
                "start_line": 1,
                "end_line": 5,
            },
            {
                "source_index": 99,  # invalid source index
                "category": "potential_bugs",
                "severity": "low",
                "title": "Invalid source",
                "description": "Bad index",
            },
            {
                "source_index": 1,
                "category": "security_vulnerabilities",
                "severity": "high",
                "title": "Unsafe eval",
                "description": "Uses eval on input.",
                "file_path": "app.py",
                "start_line": 999,  # out of chunk bounds [10..20]
                "end_line": 1005,
            },
        ],
    }
    rag = RAGService(
        groq_client=_mock_groq_with_json(groq_payload),
        groq_api_key="gsk_test",
        vector_store=store,
    )

    res = run_code_review("r1", rag_service=rag, vector_store=store)
    assert len(res.findings) == 1
    f = res.findings[0]
    assert f.file_path == "app.py"
    # Invalid lines fall back to verified chunk bounds [10..20]
    assert f.start_line == 10
    assert f.end_line == 20
    assert any("Filtered out 2" in lim for lim in res.limitations)


def test_empty_repo_and_insufficient_evidence_and_malformed_output():
    empty_store = _FakeVectorStore({})
    rag_empty = RAGService(groq_client=MagicMock(), groq_api_key="gsk_test", vector_store=empty_store)
    res_empty = run_code_review("empty_r", rag_service=rag_empty, vector_store=empty_store)
    assert res_empty.review_scope == "empty"
    assert res_empty.insufficient_evidence is True
    assert res_empty.findings == []

    store = _FakeVectorStore({"r1": [_chunk("c1", "r1", "a.py", "x = 1")]})
    rag_insuff = RAGService(
        groq_client=_mock_groq_with_json({"insufficient_evidence": True, "findings": []}),
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res_insuff = run_code_review("r1", rag_service=rag_insuff, vector_store=store)
    assert res_insuff.insufficient_evidence is True

    rag_bad = RAGService(
        groq_client=_mock_groq_with_json("not valid json at all"),
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res_bad = run_code_review("r1", rag_service=rag_bad, vector_store=store)
    assert res_bad.insufficient_evidence is True
    assert res_bad.findings == []
    assert any("malformed" in lim.lower() for lim in res_bad.limitations)


def test_file_specific_review_and_repo_isolation():
    store = _FakeVectorStore({
        "repo_a": [
            _chunk("a1", "repo_a", "target.py", "def f(): pass", 1, 5),
            _chunk("a2", "repo_a", "other.py", "def g(): pass", 1, 5),
        ],
        "repo_b": [
            _chunk("b1", "repo_b", "secret.py", "API = '123'", 1, 5),
        ],
    })
    rag = RAGService(
        groq_client=_mock_groq_with_json({"insufficient_evidence": False, "findings": []}),
        groq_api_key="gsk_test",
        vector_store=store,
    )

    res_file = run_code_review("repo_a", file_path="target.py", rag_service=rag, vector_store=store)
    assert res_file.review_scope == "file"
    assert res_file.analyzed_files == ["target.py"]

    # Requesting repo_b's file inside repo_a must not leak repo_b
    res_iso = run_code_review("repo_a", file_path="secret.py", rag_service=rag, vector_store=store)
    assert res_iso.review_scope == "empty"
    assert res_iso.insufficient_evidence is True


def test_review_api_rate_limit_provider_failure_and_validation(monkeypatch):
    store = _FakeVectorStore({
        "api_rev": [_chunk("c1", "api_rev", "app.py", "def run(): pass", 1, 5)]
    })
    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda collection_name=None: store)

    # 1. Successful endpoint call
    rag_ok = RAGService(
        groq_client=_mock_groq_with_json({
            "insufficient_evidence": False,
            "findings": [{
                "source_index": 1,
                "category": "code_quality_and_maintainability",
                "severity": "informational",
                "title": "Missing docstring",
                "description": "Function run has no docstring.",
                "file_path": "app.py",
                "start_line": 1,
                "end_line": 1,
            }],
        }),
        groq_api_key="gsk_test",
        vector_store=store,
    )
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_ok)

    client = TestClient(app)
    ok_resp = client.post("/api/analyze/review", json={"repo_id": "api_rev", "max_findings": 5})
    assert ok_resp.status_code == 200
    assert len(ok_resp.json()["findings"]) == 1

    # 2. Rate-limit (429) handling
    mock_429 = MagicMock()
    mock_429.chat.completions.create.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")
    rag_429 = RAGService(groq_client=mock_429, groq_api_key="gsk_test", vector_store=store)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_429)
    monkeypatch.setattr("app.services.rag.time.sleep", lambda _: None)

    resp_429 = client.post("/api/analyze/review", json={"repo_id": "api_rev"})
    assert resp_429.status_code == 429

    # 3. Provider permanent failure (401 -> sanitized 500)
    mock_fail = MagicMock()
    mock_fail.chat.completions.create.side_effect = RuntimeError("401 UNAUTHENTICATED key=gsk_Secret123456789012345")
    rag_fail = RAGService(groq_client=mock_fail, groq_api_key="gsk_test", vector_store=store)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_fail)

    resp_fail = client.post("/api/analyze/review", json={"repo_id": "api_rev"})
    assert resp_fail.status_code == 500
    assert "gsk_Secret" not in resp_fail.json()["detail"]

    # 4. Request validation (max_findings > 25 -> 422)
    bad_resp = client.post("/api/analyze/review", json={"repo_id": "api_rev", "max_findings": 100})
    assert bad_resp.status_code == 422


def test_code_review_uses_cached_embedding_provider_on_large_repo(monkeypatch):
    """Verify run_code_review picks up cached embedding provider for hybrid chunk selection."""
    chunks = [
        _chunk(f"c{i}", "big_repo", f"mod_{i:02d}.py", f"def fn_{i}(): pass", 1, 5, f"fn_{i}")
        for i in range(15)
    ]
    store = _FakeVectorStore({"big_repo": chunks})

    class DummyEmb:
        def embed_query(self, q: str) -> list[float]:
            return [0.1, 0.2]

    called = {"search": False}

    def fake_search_codebase(**kwargs):
        called["search"] = True
        return [chunks[-1]]

    monkeypatch.setattr("app.services.code_review.search_codebase", fake_search_codebase)
    monkeypatch.setattr("app.services.code_review.get_cached_embedding_provider", lambda: DummyEmb())

    rag = RAGService(
        groq_client=_mock_groq_with_json({"insufficient_evidence": False, "findings": []}),
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res = run_code_review("big_repo", rag_service=rag, vector_store=store)
    assert res.review_scope == "partial_repository"
    assert called["search"] is True
