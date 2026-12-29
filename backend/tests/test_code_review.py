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


def test_review_api_rate_limit_provider_failure_and_validation(monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["api_rev"])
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
    ok_resp = client.post("/api/analyze/review", json={"repo_id": "api_rev", "max_findings": 5}, headers=headers)
    assert ok_resp.status_code == 200
    assert len(ok_resp.json()["findings"]) == 1

    # 2. Rate-limit (429) handling
    mock_429 = MagicMock()
    mock_429.chat.completions.create.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")
    rag_429 = RAGService(groq_client=mock_429, groq_api_key="gsk_test", vector_store=store)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_429)
    monkeypatch.setattr("app.services.rag.time.sleep", lambda _: None)

    resp_429 = client.post("/api/analyze/review", json={"repo_id": "api_rev"}, headers=headers)
    assert resp_429.status_code == 429

    # 3. Provider permanent failure (401 -> sanitized 500)
    mock_fail = MagicMock()
    mock_fail.chat.completions.create.side_effect = RuntimeError("401 UNAUTHENTICATED key=gsk_Secret123456789012345")
    rag_fail = RAGService(groq_client=mock_fail, groq_api_key="gsk_test", vector_store=store)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_fail)

    resp_fail = client.post("/api/analyze/review", json={"repo_id": "api_rev"}, headers=headers)
    assert resp_fail.status_code == 500
    assert "gsk_Secret" not in resp_fail.json()["detail"]

    # 4. Request validation (max_findings > 25 -> 422)
    bad_resp = client.post("/api/analyze/review", json={"repo_id": "api_rev", "max_findings": 100}, headers=headers)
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


def test_large_repository_87_files_1021_chunks_batches_and_reports_limitations(monkeypatch):
    """87-file / 1021-chunk repo must batch boundedly, prioritize code, preserve citations, and report skipped files."""
    from dataclasses import replace
    from app import config as app_config
    from app.services.rag import _estimate_tokens

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_batch_max_chunks=4,
            review_batch_token_budget=2400,
            review_max_prompt_tokens=3400,
            review_max_chunk_chars=2400,
            review_max_batches=6,
        ),
    )

    chunks: list[RetrievedChunk] = []
    # 10 markdown/doc files + 77 source files across ~1021 total chunks (matches 87 files / 1021 chunks)
    doc_idx = 0
    for f_idx in range(87):
        if f_idx < 10:
            fpath = f"docs/guide_{f_idx:02d}.md"
            chunk_count = 10
        else:
            fpath = f"backend/app/mod_{f_idx:02d}.py"
            chunk_count = 12 if f_idx < 84 else 11
        for k in range(chunk_count):
            doc_idx += 1
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"c_{doc_idx}",
                    repo_id="repo_87",
                    file_path=fpath,
                    language="Markdown" if fpath.endswith(".md") else "Python",
                    symbol_name=None if fpath.endswith(".md") else f"fn_{f_idx}_{k}",
                    symbol_type="block" if fpath.endswith(".md") else "function",
                    start_line=(k * 10) + 1,
                    end_line=(k * 10) + 8,
                    content=(
                        f"# Documentation {k}"
                        if fpath.endswith(".md")
                        else f"def fn_{f_idx}_{k}(x):\n    return eval(x)\n"
                    ),
                    distance=0.1,
                )
            )

    assert len({c.file_path for c in chunks}) == 87
    assert len(chunks) == 1021

    store = _FakeVectorStore({"repo_87": chunks})
    captured_prompts: list[str] = []

    class DummyEmb:
        def embed_query(self, q: str) -> list[float]:
            return [0.1, 0.2]

    monkeypatch.setattr("app.services.code_review.search_codebase", lambda **kw: chunks[:5] + chunks[200:215])

    def fake_create(**kwargs):
        prompt_text = kwargs["messages"][1]["content"]
        captured_prompts.append(prompt_text)
        # Emit a verified finding on Source 1 of the first two batches only
        if len(captured_prompts) <= 2:
            payload = {
                "insufficient_evidence": False,
                "findings": [{
                    "source_index": 1,
                    "category": "security_vulnerabilities",
                    "severity": "high" if len(captured_prompts) == 1 else "medium",
                    "title": f"Unsafe eval in batch {len(captured_prompts)}",
                    "description": "Dynamic evaluation of input.",
                }],
            }
        else:
            payload = {"insufficient_evidence": False, "findings": []}
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = fake_create
    rag = RAGService(groq_client=mock_client, groq_api_key="gsk_test", vector_store=store)

    res = run_code_review(
        "repo_87",
        max_findings=5,
        rag_service=rag,
        vector_store=store,
        embedding_service=DummyEmb(),
    )

    assert res.review_scope == "partial_repository"
    assert res.insufficient_evidence is False
    # 12 chunks packed with max 4 per batch -> 3 bounded batches (never 1 giant call)
    assert len(captured_prompts) == 3
    assert res.execution_metadata["batches_executed"] == 3
    assert res.execution_metadata["total_repo_files"] == 87
    assert res.execution_metadata["total_repo_chunks"] == 1021
    assert res.execution_metadata["chunks_analyzed"] == 12
    assert len(res.findings) == 2
    # Citations are sequentially renumbered cleanly across merged batches
    assert [f.citation.citation_id for f in res.findings] == [1, 2]
    assert [f.finding_id for f in res.findings] == ["REV-001", "REV-002"]
    assert all(_estimate_tokens(p) <= 3400 for p in captured_prompts)
    # Skipped files limitation explicitly reported
    assert any("87 indexed files" in lim and "skipped" in lim.lower() for lim in res.limitations)


def test_oversized_chunks_are_trimmed_and_split_to_stay_under_prompt_limit(monkeypatch):
    """Huge single/repo chunks must be trimmed and batched within prompt token limits."""
    from dataclasses import replace
    from app import config as app_config
    from app.services.rag import _estimate_tokens

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_max_file_chunks=24,
            review_batch_max_chunks=4,
            review_batch_token_budget=1000,
            review_max_prompt_tokens=2000,
            review_max_chunk_chars=1600,
            review_max_batches=6,
        ),
    )

    huge_code = "\n".join(f"const line_{i} = 'x' * 50;" for i in range(400))  # ~12,000 chars each
    chunks = [
        _chunk(f"huge_{i}", "r_huge", "src/huge.ts", huge_code, (i * 50) + 1, (i * 50) + 50, f"blk_{i}")
        for i in range(4)
    ]
    store = _FakeVectorStore({"r_huge": chunks})
    prompts_seen: list[str] = []

    def fake_create(**kwargs):
        prompts_seen.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"insufficient_evidence": False, "findings": []})))]
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = fake_create
    rag = RAGService(groq_client=mock_client, groq_api_key="gsk_test", vector_store=store)

    res = run_code_review("r_huge", file_path="src/huge.ts", rag_service=rag, vector_store=store)
    assert res.review_scope == "file"
    assert res.insufficient_evidence is False
    assert len(prompts_seen) >= 2
    assert all(_estimate_tokens(p) <= 2000 for p in prompts_seen)
    assert int(res.execution_metadata["truncated_chunks"]) >= 1
    assert any("trimmed" in lim.lower() for lim in res.limitations)


def test_http_413_fast_fail_adaptive_batch_splitting_and_endpoint_status(monkeypatch, create_test_user):
    """Verify HTTP 413 triggers fast-fail + adaptive batch splitting, and unrecoverable 413 maps to HTTP 413."""
    from dataclasses import replace
    from app import config as app_config

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_batch_max_chunks=4,
            review_batch_token_budget=10000,
            review_max_prompt_tokens=10000,
            review_max_chunk_chars=2400,
            review_max_batches=6,
        ),
    )

    chunks = [
        _chunk(f"c{i}", "split_repo", f"f{i}.py", f"def fn_{i}():\n    eval('1')\n", 1, 5, f"fn_{i}")
        for i in range(4)
    ]
    store = _FakeVectorStore({"split_repo": chunks})

    seen_source_counts: list[int] = []

    def split_side_effect(**kwargs):
        prompt_text = kwargs["messages"][1]["content"]
        src_count = prompt_text.count("[Source ")
        seen_source_counts.append(src_count)
        if src_count > 2:
            raise RuntimeError(
                "Error code: 413 - {'error': {'message': 'Request too large for model', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "insufficient_evidence": False,
                "findings": [{
                    "source_index": 1,
                    "category": "security_vulnerabilities",
                    "severity": "high",
                    "title": f"Unsafe eval after split ({len(seen_source_counts)})",
                    "description": "Evaluates dynamic expression.",
                }],
            })))]
        )

    mock_split = MagicMock()
    mock_split.chat.completions.create.side_effect = split_side_effect
    rag_split = RAGService(groq_client=mock_split, groq_api_key="gsk_test", vector_store=store)

    res = run_code_review("split_repo", rag_service=rag_split, vector_store=store)
    # First attempt (4 sources) failed fast (1 call, NOT 3 retries!), split into 2+2 which succeeded
    assert seen_source_counts == [4, 2, 2]
    assert len(res.findings) == 2
    assert any("413" in lim or "split" in lim.lower() for lim in res.limitations)

    # Endpoint test when every request exceeds provider 413 limit
    _, _, headers = create_test_user(owned_repos=["api_413"])
    single_store = _FakeVectorStore({
        "api_413": [_chunk("c1", "api_413", "big.py", "def big(): pass", 1, 5)]
    })
    monkeypatch.setattr("app.services.vector_store.get_vector_store", lambda collection_name=None: single_store)

    mock_always_413 = MagicMock()
    mock_always_413.chat.completions.create.side_effect = RuntimeError(
        "Error code: 413 - {'error': {'message': 'Request too large for model', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
    )
    rag_always_413 = RAGService(groq_client=mock_always_413, groq_api_key="gsk_test", vector_store=single_store)
    monkeypatch.setattr("app.services.code_review.get_rag_service", lambda: rag_always_413)

    client = TestClient(app)
    resp_413 = client.post("/api/analyze/review", json={"repo_id": "api_413"}, headers=headers)
    assert resp_413.status_code == 413
    assert "payload" in resp_413.json()["detail"].lower() or "token" in resp_413.json()["detail"].lower()
    # Small single chunk cannot shrink meaningfully -> fails fast on 1 call cleanly (no retries)
    assert mock_always_413.chat.completions.create.call_count == 1


def test_resilient_structured_output_parsing_and_malformed_variants(monkeypatch):
    """Ensure fences, thinking tags, trailing commas, top-level arrays, string indices, and partial outputs are handled safely."""
    from dataclasses import replace
    from app import config as app_config

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_batch_max_chunks=2,
            review_batch_token_budget=2400,
            review_max_batches=6,
        ),
    )

    chunks = [
        _chunk("c1", "r_fmt", "backend/app/service.py", "def run(cmd):\n    eval(cmd)", 10, 20, "run"),
    ]
    store = _FakeVectorStore({"r_fmt": chunks})

    # 1. Reasoning block + fenced JSON + trailing commas + stringified source/lines + basename path
    noisy_json = (
        "<think>Inspecting snippet 1 carefully.</think>\n"
        "Here are the findings:\n```json\n"
        "{\n"
        '  "insufficient_evidence": false,\n'
        '  "issues": [\n'
        "    {\n"
        '      "source_index": "1",\n'
        '      "category": "security",\n'
        '      "severity": "high",\n'
        '      "title": "Eval injection",\n'
        '      "description": "Arbitrary eval call.",\n'
        '      "file_path": "service.py",\n'
        '      "start_line": "11",\n'
        '      "end_line": "11",\n'
        "    },\n"
        "  ],\n"
        "}\n```"
    )
    rag_noisy = RAGService(groq_client=_mock_groq_with_json(noisy_json), groq_api_key="gsk_test", vector_store=store)
    res_noisy = run_code_review("r_fmt", file_path="backend/app/service.py", rag_service=rag_noisy, vector_store=store)
    assert res_noisy.insufficient_evidence is False
    assert len(res_noisy.findings) == 1
    assert res_noisy.findings[0].file_path == "backend/app/service.py"
    assert res_noisy.findings[0].start_line == 11
    assert res_noisy.findings[0].category == "security_vulnerabilities"

    # 2. Top-level array truncated mid-second finding still preserves complete first finding
    truncated_array = (
        '[{"source_index": 1, "category": "bug", "severity": "medium", '
        '"title": "Unvalidated input", "description": "Missing check."}, '
        '{"source_index": 1, "title": "Truncated object'
    )
    rag_trunc = RAGService(groq_client=_mock_groq_with_json(truncated_array), groq_api_key="gsk_test", vector_store=store)
    res_trunc = run_code_review("r_fmt", file_path="backend/app/service.py", rag_service=rag_trunc, vector_store=store)
    assert len(res_trunc.findings) == 1
    assert res_trunc.findings[0].category == "potential_bugs"
    assert res_trunc.insufficient_evidence is False

    # 3. Clean file with empty findings and insufficient_evidence=false must stay insufficient_evidence=False
    rag_clean = RAGService(
        groq_client=_mock_groq_with_json({"insufficient_evidence": False, "findings": []}),
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res_clean = run_code_review("r_fmt", file_path="backend/app/service.py", rag_service=rag_clean, vector_store=store)
    assert res_clean.insufficient_evidence is False
    assert res_clean.findings == []

    # 4. Multi-batch review where batch 1 succeeds and batch 2 returns malformed text preserves batch 1 + reports limitation
    multi_chunks = [
        _chunk("m1", "r_multi", "a.py", "def f(): eval('x')", 1, 3),
        _chunk("m2", "r_multi", "b.py", "def g(): return 1", 1, 3),
        _chunk("m3", "r_multi", "c.py", "def h(): return 2", 1, 3),
    ]
    multi_store = _FakeVectorStore({"r_multi": multi_chunks})
    mock_multi = MagicMock()
    mock_multi.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "insufficient_evidence": False,
            "findings": [{
                "source_index": 1,
                "category": "security_vulnerabilities",
                "severity": "high",
                "title": "Unsafe eval",
                "description": "Evaluates string literal.",
            }],
        })))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="completely broken {{{ output"))]),
    ]
    rag_multi = RAGService(groq_client=mock_multi, groq_api_key="gsk_test", vector_store=multi_store)
    res_multi = run_code_review("r_multi", rag_service=rag_multi, vector_store=multi_store)
    assert res_multi.insufficient_evidence is False
    assert len(res_multi.findings) == 1
    assert any("malformed structured output" in lim.lower() for lim in res_multi.limitations)


def test_reasoning_token_budget_kwargs_and_non_reasoning_model_fallback():
    """Verify configured review budget/reasoning defaults and safe fallback across models/stubs."""
    from app.config import settings as app_settings

    assert app_settings.review_max_output_tokens >= 2800
    assert app_settings.review_reasoning_effort == "low"

    chunks = [_chunk("k1", "r_kw", "app.py", "def run(): return 1", 1, 5, "run")]
    store = _FakeVectorStore({"r_kw": chunks})

    # 1. Reasoning model (openai/gpt-oss-20b) receives reasoning_effort="low" and max_completion_tokens
    mock_reasoning = _mock_groq_with_json({"insufficient_evidence": False, "findings": []})
    rag_reasoning = RAGService(
        groq_client=mock_reasoning,
        model="openai/gpt-oss-20b",
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res_ok = run_code_review("r_kw", rag_service=rag_reasoning, vector_store=store)
    assert res_ok.insufficient_evidence is False
    assert res_ok.execution_metadata["max_output_tokens"] == app_settings.review_max_output_tokens
    assert res_ok.execution_metadata["reasoning_effort"] == "low"
    call_kwargs = mock_reasoning.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_completion_tokens"] == app_settings.review_max_output_tokens
    assert call_kwargs["reasoning_effort"] == "low"

    # 2. Non-reasoning model does NOT receive reasoning_effort
    mock_llama = _mock_groq_with_json({"insufficient_evidence": False, "findings": []})
    rag_llama = RAGService(
        groq_client=mock_llama,
        model="llama-3.1-8b-instant",
        groq_api_key="gsk_test",
        vector_store=store,
    )
    run_code_review("r_kw", rag_service=rag_llama, vector_store=store)
    llama_kwargs = mock_llama.chat.completions.create.call_args.kwargs
    assert "reasoning_effort" not in llama_kwargs
    assert llama_kwargs["max_completion_tokens"] == app_settings.review_max_output_tokens

    # 3. Strict custom stub rejecting max_completion_tokens degrades safely to max_tokens
    seen_calls: list[dict] = []

    def legacy_only_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if "max_completion_tokens" in kwargs:
            raise TypeError("unexpected keyword argument 'max_completion_tokens'")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"insufficient_evidence": False, "findings": []})))]
        )

    mock_legacy = MagicMock()
    mock_legacy.chat.completions.create.side_effect = legacy_only_create
    rag_legacy = RAGService(
        groq_client=mock_legacy,
        model="openai/gpt-oss-20b",
        groq_api_key="gsk_test",
        vector_store=store,
    )
    res_legacy = run_code_review("r_kw", rag_service=rag_legacy, vector_store=store)
    assert res_legacy.insufficient_evidence is False
    assert seen_calls[-1]["max_tokens"] == app_settings.review_max_output_tokens


def test_reasoning_token_exhaustion_splits_multi_chunk_and_flags_single_chunk(monkeypatch):
    """Reasoning exhaustion splits multi-chunk batches to recover findings and flags unrecoverable exhaustion."""
    from dataclasses import replace
    from app import config as app_config

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_batch_max_chunks=4,
            review_batch_token_budget=10000,
            review_max_prompt_tokens=10000,
            review_max_chunk_chars=2400,
            review_max_batches=6,
            review_max_output_tokens=2800,
            review_reasoning_effort="low",
        ),
    )

    chunks = [
        _chunk(f"c{i}", "r_exh", f"mod_{i}.py", f"def fn_{i}(x):\n    return eval(x)\n", 1, 5, f"fn_{i}")
        for i in range(4)
    ]
    store = _FakeVectorStore({"r_exh": chunks})

    seen_src_counts: list[int] = []

    def split_on_reasoning_exhaustion(**kwargs):
        src_count = kwargs["messages"][1]["content"].count("[Source ")
        seen_src_counts.append(src_count)
        if src_count > 2:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content="", reasoning="internal chain of thought..."),
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=1900,
                    completion_tokens=1200,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=1198),
                ),
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=json.dumps({
                            "insufficient_evidence": False,
                            "findings": [{
                                "source_index": 1,
                                "category": "security_vulnerabilities",
                                "severity": "high",
                                "confidence": "confirmed",
                                "title": f"Eval injection in split {len(seen_src_counts)}",
                                "description": "Uses eval directly.",
                            }],
                        })
                    ),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=300,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=120),
            ),
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = split_on_reasoning_exhaustion
    rag = RAGService(groq_client=mock_client, groq_api_key="gsk_test", vector_store=store)

    res_split = run_code_review("r_exh", rag_service=rag, vector_store=store)
    assert seen_src_counts == [4, 2, 2]
    assert res_split.insufficient_evidence is False
    assert len(res_split.findings) == 2
    assert res_split.execution_metadata["batches_executed"] == 2
    assert res_split.execution_metadata["batches_succeeded"] == 2
    assert res_split.execution_metadata["batches_failed"] == 0
    assert any("reasoning" in lim.lower() and "split" in lim.lower() for lim in res_split.limitations)

    # Single-chunk reasoning exhaustion cannot split further and must mark insufficient_evidence=True
    single_store = _FakeVectorStore({
        "r_exh_one": [_chunk("one", "r_exh_one", "solo.py", "def solo(): pass", 1, 5, "solo")]
    })
    mock_exhausted = MagicMock()
    mock_exhausted.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content="", reasoning="exceeded output tokens"),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=900,
            completion_tokens=2800,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2800),
        ),
    )
    rag_one = RAGService(groq_client=mock_exhausted, groq_api_key="gsk_test", vector_store=single_store)
    res_one = run_code_review("r_exh_one", file_path="solo.py", rag_service=rag_one, vector_store=single_store)
    assert res_one.insufficient_evidence is True
    assert res_one.findings == []
    assert res_one.execution_metadata["batches_reasoning_exhausted"] == 1
    assert res_one.execution_metadata["batches_failed"] == 1
    assert any("reasoning" in lim.lower() and "malformed" in lim.lower() for lim in res_one.limitations)


def test_majority_failed_and_clean_vs_incomplete_insufficient_evidence_reporting(monkeypatch):
    """Distinguish genuinely clean zero-finding runs from partial/majority-failed reviews."""
    from dataclasses import replace
    from app import config as app_config

    monkeypatch.setattr(
        "app.services.code_review.settings",
        replace(
            app_config.settings,
            review_max_chunks=12,
            review_max_file_chunks=24,
            review_batch_max_chunks=2,
            review_batch_token_budget=10000,
            review_max_prompt_tokens=10000,
            review_max_chunk_chars=2400,
            review_max_batches=6,
            review_max_output_tokens=2800,
            review_reasoning_effort="low",
        ),
    )

    chunks_12 = [
        _chunk(f"c{i}", "r_cov", f"f_{i:02d}.py", f"def fn_{i}():\n    return {i}\n", 1, 5, f"fn_{i}")
        for i in range(12)
    ]
    store = _FakeVectorStore({"r_cov": chunks_12})  # 12 chunks / 2 per batch = 6 batches

    def _msg(content: str, *, finish: str = "stop", rtok: int = 40, ctok: int = 120):
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=500,
                completion_tokens=ctok,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=rtok),
            ),
        )

    # 1. Exact QA regression bug: 5 of 6 batches malformed/exhausted + 1 clean empty -> MUST be insufficient_evidence=True
    mock_5_of_6 = MagicMock()
    mock_5_of_6.chat.completions.create.side_effect = [
        _msg(json.dumps({"insufficient_evidence": False, "findings": []})),
        _msg("not-json-1"),
        _msg("not-json-2"),
        _msg("not-json-3"),
        _msg("not-json-4"),
        _msg("not-json-5"),
    ]
    rag_5_of_6 = RAGService(groq_client=mock_5_of_6, groq_api_key="gsk_test", vector_store=store)
    res_5_of_6 = run_code_review("r_cov", rag_service=rag_5_of_6, vector_store=store)
    assert res_5_of_6.insufficient_evidence is True
    assert res_5_of_6.findings == []
    assert res_5_of_6.execution_metadata["batches_executed"] == 6
    assert res_5_of_6.execution_metadata["batches_succeeded"] == 1
    assert res_5_of_6.execution_metadata["batches_failed"] == 5
    assert any("5 of 6" in lim and "malformed structured output" in lim.lower() for lim in res_5_of_6.limitations)
    assert any("insufficient" in lim.lower() for lim in res_5_of_6.limitations)

    # Compatible response schema verification
    dumped = res_5_of_6.model_dump()
    for required_key in (
        "repository_id",
        "review_scope",
        "analyzed_files",
        "findings",
        "severity_summary",
        "category_summary",
        "insufficient_evidence",
        "limitations",
        "execution_metadata",
    ):
        assert required_key in dumped

    # 2. Genuinely clean multi-batch review (6 of 6 batches succeed cleanly with findings=[]) -> insufficient_evidence=False
    mock_clean = MagicMock()
    mock_clean.chat.completions.create.return_value = _msg(
        json.dumps({"insufficient_evidence": False, "findings": []})
    )
    rag_clean = RAGService(groq_client=mock_clean, groq_api_key="gsk_test", vector_store=store)
    res_clean = run_code_review("r_cov", rag_service=rag_clean, vector_store=store)
    assert res_clean.insufficient_evidence is False
    assert res_clean.findings == []
    assert res_clean.execution_metadata["batches_executed"] == 6
    assert res_clean.execution_metadata["batches_succeeded"] == 6
    assert res_clean.execution_metadata["batches_failed"] == 0
    assert not any("malformed" in lim.lower() for lim in res_clean.limitations)

    # 3. Mixed 3-batch review where majority (2 of 3) fail and 1 produces a verified finding -> insufficient_evidence=True + preserves finding
    chunks_6 = chunks_12[:6]
    store_6 = _FakeVectorStore({"r_cov_6": chunks_6})  # 3 batches
    mock_2_of_3 = MagicMock()
    mock_2_of_3.chat.completions.create.side_effect = [
        _msg(json.dumps({
            "insufficient_evidence": False,
            "findings": [{
                "source_index": 1,
                "category": "potential_bugs",
                "severity": "medium",
                "confidence": "likely",
                "title": "Sample verified issue",
                "description": "Issue verified in batch 1.",
            }],
        })),
        _msg("broken-output-2"),
        _msg("broken-output-3"),
    ]
    rag_2_of_3 = RAGService(groq_client=mock_2_of_3, groq_api_key="gsk_test", vector_store=store_6)
    res_2_of_3 = run_code_review("r_cov_6", rag_service=rag_2_of_3, vector_store=store_6)
    assert res_2_of_3.insufficient_evidence is True
    assert len(res_2_of_3.findings) == 1
    assert res_2_of_3.findings[0].citation.file_path == "f_00.py"
    assert res_2_of_3.execution_metadata["batches_succeeded"] == 1
    assert res_2_of_3.execution_metadata["batches_failed"] == 2
    assert any("2 of 3" in lim for lim in res_2_of_3.limitations)

    # 4. Ungrounded-only findings (all findings fail citation validation) must NOT look clean -> insufficient_evidence=True
    mock_ungrounded = MagicMock()
    mock_ungrounded.chat.completions.create.return_value = _msg(json.dumps({
        "insufficient_evidence": False,
        "findings": [{
            "source_index": 99,
            "category": "security_vulnerabilities",
            "severity": "high",
            "title": "Fabricated finding",
            "description": "Wrong source index.",
        }],
    }))
    one_store = _FakeVectorStore({"r_ungr": [chunks_12[0]]})
    rag_ungr = RAGService(groq_client=mock_ungrounded, groq_api_key="gsk_test", vector_store=one_store)
    res_ungr = run_code_review("r_ungr", rag_service=rag_ungr, vector_store=one_store)
    assert res_ungr.insufficient_evidence is True
    assert res_ungr.findings == []
    assert any("Filtered out 1" in lim for lim in res_ungr.limitations)


