"""Unit and API tests for the RAG Evaluation Engine and Telemetry Store."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.schemas import EvalDatasetItem, RetrievedChunk
from app.services.evaluator import (
    load_telemetry_metrics,
    record_query_telemetry,
    run_retrieval_evaluation,
)
from app.services.rag import INSUFFICIENT_EVIDENCE_PHRASE, RAGService


class _FakeEmbedder:
    def embed_query(self, q: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeVectorStore:
    collection_name = "eval_test_col"

    def __init__(self, chunks_by_repo: dict[str, list[RetrievedChunk]]):
        self._data = chunks_by_repo

    def count(self, repo_id: str | None = None) -> int:
        return len(self._data.get(repo_id or "", []))

    def query(self, query_embedding, repo_id: str, top_k: int = 5):
        return list(self._data.get(repo_id, []))[:top_k]

    def get_repo_chunks(self, repo_id: str):
        return list(self._data.get(repo_id, []))


def _chunk(
    chunk_id: str,
    repo_id: str,
    file_path: str,
    content: str,
    symbol_name: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language="Python",
        symbol_name=symbol_name,
        symbol_type="function",
        start_line=1,
        end_line=10,
        content=content,
        distance=0.15,
    )


def test_precision_recall_mrr_and_symbol_hit():
    store = _FakeVectorStore({
        "eval_repo": [
            _chunk("c1", "eval_repo", "other.py", "def unrelated(): pass", "unrelated"),
            _chunk("c2", "eval_repo", "ml/knn.py", "class KNN:\n    def fit(self): pass", "KNN"),
            _chunk("c3", "eval_repo", "ml/train.py", "def train(): pass", "train"),
            _chunk("c4", "eval_repo", "ml/eval.py", "def score(): pass", "score"),
        ]
    })
    dataset = [
        EvalDatasetItem(
            query="KNN fit",
            relevant_files=["ml/knn.py", "ml/train.py"],
            expected_symbols=["KNN"],
        )
    ]

    res = run_retrieval_evaluation(
        repo_id="eval_repo",
        dataset=dataset,
        top_k=4,
        search_mode="semantic",
        embedding_service=_FakeEmbedder(),
        vector_store=store,
    )
    assert res.summary.evaluated_with_ground_truth == 1
    assert res.summary.precision_at_k == 0.5  # 2 hits in top 4
    assert res.summary.recall_at_k == 1.0     # 2/2 relevant files found
    assert res.summary.mrr == 0.5             # first hit at rank 2 -> 1/2
    assert res.summary.symbol_hit_rate == 1.0
    assert res.summary.zero_hit_count == 0


def test_empty_dataset_missing_gt_and_zero_hits():
    store = _FakeVectorStore({
        "r1": [_chunk("c1", "r1", "a.py", "def alpha(): pass", "alpha")]
    })

    empty_res = run_retrieval_evaluation(
        "r1", [], top_k=5, embedding_service=_FakeEmbedder(), vector_store=store
    )
    assert empty_res.summary.total_examples == 0
    assert empty_res.summary.precision_at_k is None

    mixed_ds = [
        EvalDatasetItem(query="alpha", relevant_files=["does_not_exist.py"]),
        EvalDatasetItem(query="unlabeled query"),  # missing ground truth
    ]
    mixed_res = run_retrieval_evaluation(
        "r1", mixed_ds, top_k=2, search_mode="semantic", embedding_service=_FakeEmbedder(), vector_store=store
    )
    assert mixed_res.summary.total_examples == 2
    assert mixed_res.summary.evaluated_with_ground_truth == 1
    assert mixed_res.summary.missing_ground_truth_count == 1
    assert mixed_res.summary.precision_at_k == 0.0
    assert mixed_res.summary.recall_at_k == 0.0
    assert mixed_res.summary.mrr == 0.0
    assert mixed_res.summary.zero_hit_count == 1


def test_eval_repo_isolation_and_invalid_input():
    store = _FakeVectorStore({
        "repo_a": [_chunk("a1", "repo_a", "a.py", "def a_fn(): pass", "a_fn")],
        "repo_b": [_chunk("b1", "repo_b", "secret_b.py", "def b_fn(): pass", "b_fn")],
    })
    res = run_retrieval_evaluation(
        "repo_a",
        [EvalDatasetItem(query="b_fn", relevant_files=["secret_b.py"])],
        top_k=5,
        embedding_service=_FakeEmbedder(),
        vector_store=store,
    )
    assert res.summary.zero_hit_count == 1
    assert all("secret_b.py" not in f for f in res.results[0].retrieved_files)

    with pytest.raises(ValueError, match="repo_id"):
        run_retrieval_evaluation("", [])
    with pytest.raises(ValueError, match="top_k"):
        run_retrieval_evaluation("repo_a", [], top_k=0)


def test_telemetry_persistence_citation_coverage_and_rag_hook(tmp_path: Path):
    tpath = tmp_path / "telemetry.jsonl"
    chunks = [
        _chunk("c1", "r1", "a.py", "SECRET_SOURCE_CODE_SHOULD_NOT_PERSIST"),
        _chunk("c2", "r1", "b.py", "MORE_SOURCE_CODE"),
    ]

    record_query_telemetry(
        repo_id="r1",
        search_mode="hybrid",
        top_k=5,
        retrieved_chunks=chunks,
        citations_count=1,
        insufficient_evidence=False,
        retrieval_latency_ms=12.5,
        total_latency_ms=120.0,
        telemetry_path=tpath,
    )
    record_query_telemetry(
        repo_id="r2",
        search_mode="semantic",
        top_k=5,
        retrieved_chunks=chunks,
        citations_count=0,
        insufficient_evidence=True,
        retrieval_latency_ms=8.0,
        total_latency_ms=90.0,
        telemetry_path=tpath,
    )

    raw_text = tpath.read_text(encoding="utf-8")
    assert "SECRET_SOURCE_CODE_SHOULD_NOT_PERSIST" not in raw_text

    metrics_r1 = load_telemetry_metrics(repo_id="r1", telemetry_path=tpath)
    assert metrics_r1.total_queries == 1
    assert metrics_r1.avg_citation_coverage == 0.5
    assert metrics_r1.cited_answer_rate == 1.0
    assert metrics_r1.insufficient_evidence_rate == 0.0

    metrics_all = load_telemetry_metrics(telemetry_path=tpath)
    assert metrics_all.total_queries == 2
    assert metrics_all.insufficient_evidence_rate == 0.5
    assert metrics_all.search_mode_breakdown == {"hybrid": 1, "semantic": 1}

    # Verify RAGService.answer_question persists telemetry when telemetry_path is set
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=INSUFFICIENT_EVIDENCE_PHRASE))]
    )
    rag = RAGService(
        groq_client=mock_groq,
        groq_api_key="gsk_test_key_never_stored",
        embedding_service=_FakeEmbedder(),
        vector_store=_FakeVectorStore({"r1": chunks}),
        telemetry_path=str(tpath),
    )
    rag.answer_question("r1", "What does a.py do?")
    assert "gsk_test_key_never_stored" not in tpath.read_text(encoding="utf-8")
    metrics_r1_after = load_telemetry_metrics(repo_id="r1", telemetry_path=tpath)
    assert metrics_r1_after.total_queries == 2
    assert metrics_r1_after.insufficient_evidence_rate == 0.5


def test_eval_api_endpoints(monkeypatch, tmp_path: Path, create_test_user):
    user, _, headers = create_test_user(owned_repos=["api_eval"])
    tpath = tmp_path / "api_telemetry.jsonl"
    record_query_telemetry(
        repo_id="api_eval",
        search_mode="hybrid",
        top_k=5,
        retrieved_chunks=[_chunk("c1", "api_eval", "app.py", "def run(): pass")],
        citations_count=1,
        insufficient_evidence=False,
        retrieval_latency_ms=10.0,
        total_latency_ms=100.0,
        telemetry_path=tpath,
        user_id=user.id,
    )
    monkeypatch.setattr("app.services.evaluator.get_telemetry_path", lambda p=None: tpath)

    store = _FakeVectorStore({
        "api_eval": [_chunk("c1", "api_eval", "app.py", "def run(): pass", "run")]
    })
    monkeypatch.setattr("app.services.evaluator.get_vector_store", lambda collection_name=None: store)
    monkeypatch.setattr("app.services.pipeline.get_embedding_provider", lambda: _FakeEmbedder())

    client = TestClient(app)

    m_resp = client.get("/api/eval/metrics", params={"repo_id": "api_eval"}, headers=headers)
    assert m_resp.status_code == 200
    assert m_resp.json()["total_queries"] == 1
    assert m_resp.json()["avg_citation_coverage"] == 1.0

    r_resp = client.post(
        "/api/eval/run",
        json={
            "repo_id": "api_eval",
            "top_k": 5,
            "search_mode": "hybrid",
            "dataset": [{"query": "run", "relevant_files": ["app.py"]}],
        },
        headers=headers,
    )
    assert r_resp.status_code == 200
    rdata = r_resp.json()
    assert rdata["summary"]["precision_at_k"] == 0.2
    assert rdata["summary"]["recall_at_k"] == 1.0
    assert rdata["summary"]["mrr"] == 1.0

    bad_resp = client.post(
        "/api/eval/run",
        json={"repo_id": "api_eval", "dataset": [{"query": ""}]},
        headers=headers,
    )
    assert bad_resp.status_code == 422
