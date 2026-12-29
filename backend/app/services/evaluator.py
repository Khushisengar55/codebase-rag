"""Lightweight RAG Evaluation Engine and Telemetry Store.

Separates:
1. Ground-truth IR evaluation metrics (Precision@K, Recall@K, MRR) executed
   via `run_retrieval_evaluation` against labeled examples.
2. Runtime telemetry metrics (retrieval latency, citation coverage,
   insufficient-evidence rate) persisted in lightweight JSONL storage.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from app.config import settings
from app.schemas import (
    EvalDatasetItem,
    EvalItemResult,
    EvalRetrievalSummary,
    EvalRunResponse,
    EvalTelemetryMetricsResponse,
    RetrievedChunk,
)
from app.services.embeddings import BaseEmbeddingProvider
from app.services.pipeline import search_codebase
from app.services.vector_store import ChromaVectorStore, get_vector_store

_TELEMETRY_LOCK = threading.Lock()


def get_telemetry_path(custom_path: str | Path | None = None) -> Path:
    """Resolve the JSONL telemetry file path."""
    if custom_path is not None:
        return Path(custom_path)
    if settings.eval_telemetry_path:
        return Path(settings.eval_telemetry_path)
    return Path(settings.chroma_persist_dir) / "eval_telemetry.jsonl"


def record_query_telemetry(
    repo_id: str,
    search_mode: str,
    top_k: int,
    retrieved_chunks: list[RetrievedChunk],
    citations_count: int,
    insufficient_evidence: bool,
    retrieval_latency_ms: float,
    total_latency_ms: float,
    telemetry_path: str | Path | None = None,
    user_id: str | None = None,
) -> None:
    """Append a lightweight telemetry record to JSONL without storing secrets or source code."""
    if telemetry_path is None and os.getenv("PYTEST_CURRENT_TEST"):
        return

    path = get_telemetry_path(telemetry_path)
    clean_user_id = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
    retrieved_count = len(retrieved_chunks)
    citation_coverage = (
        round(min(1.0, citations_count / retrieved_count), 4)
        if retrieved_count > 0
        else 0.0
    )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": clean_user_id,
        "repo_id": repo_id,
        "search_mode": search_mode,
        "top_k": top_k,
        "retrieved_chunk_ids": [c.chunk_id for c in retrieved_chunks],
        "retrieved_file_paths": [c.file_path for c in retrieved_chunks],
        "retrieved_chunks_count": retrieved_count,
        "citations_count": citations_count,
        "citation_coverage": citation_coverage,
        "insufficient_evidence": bool(insufficient_evidence),
        "retrieval_latency_ms": round(retrieval_latency_ms, 3),
        "total_latency_ms": round(total_latency_ms, 3),
    }

    with _TELEMETRY_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def load_telemetry_metrics(
    repo_id: str | None = None,
    telemetry_path: str | Path | None = None,
    recent_limit: int = 20,
    user_id: str | None = None,
    allowed_repo_ids: set[str] | frozenset[str] | None = None,
) -> EvalTelemetryMetricsResponse:
    """Aggregate runtime telemetry metrics, scoped by repo_id and/or user ownership."""
    clean_repo_id = repo_id.strip() if repo_id and repo_id.strip() else None
    clean_user_id = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
    path = get_telemetry_path(telemetry_path)

    if allowed_repo_ids is not None and not allowed_repo_ids:
        return EvalTelemetryMetricsResponse(repository_id=clean_repo_id)

    if not path.exists():
        return EvalTelemetryMetricsResponse(repository_id=clean_repo_id)

    records: list[dict[str, Any]] = []
    with _TELEMETRY_LOCK:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec_repo = rec.get("repo_id")
                if clean_repo_id is not None and rec_repo != clean_repo_id:
                    continue
                if allowed_repo_ids is not None and rec_repo not in allowed_repo_ids:
                    continue
                if clean_user_id is not None:
                    rec_uid = rec.get("user_id")
                    if isinstance(rec_uid, str) and rec_uid.strip() and rec_uid.strip() != clean_user_id:
                        continue
                records.append({k: v for k, v in rec.items() if k != "user_id"})

    total = len(records)
    if total == 0:
        return EvalTelemetryMetricsResponse(repository_id=clean_repo_id)

    avg_ret_ms = round(sum(float(r.get("retrieval_latency_ms", 0.0)) for r in records) / total, 3)
    avg_tot_ms = round(sum(float(r.get("total_latency_ms", 0.0)) for r in records) / total, 3)
    avg_cov = round(sum(float(r.get("citation_coverage", 0.0)) for r in records) / total, 4)
    cited_count = sum(1 for r in records if int(r.get("citations_count", 0)) > 0)
    insuff_count = sum(1 for r in records if bool(r.get("insufficient_evidence", False)))
    mode_counts = dict(Counter(str(r.get("search_mode", "hybrid")) for r in records))

    return EvalTelemetryMetricsResponse(
        repository_id=clean_repo_id,
        total_queries=total,
        avg_retrieval_latency_ms=avg_ret_ms,
        avg_total_latency_ms=avg_tot_ms,
        avg_citation_coverage=avg_cov,
        cited_answer_rate=round(cited_count / total, 4),
        insufficient_evidence_rate=round(insuff_count / total, 4),
        search_mode_breakdown=mode_counts,
        recent_records=records[-max(1, recent_limit):],
    )


def _norm_path(p: str) -> str:
    return p.strip().replace("\\", "/").lstrip("./")


def run_retrieval_evaluation(
    repo_id: str,
    dataset: list[EvalDatasetItem],
    top_k: int = 5,
    search_mode: str = "hybrid",
    embedding_service: BaseEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    user_id: str | None = None,
) -> EvalRunResponse:
    """Evaluate retrieval quality (Precision@K, Recall@K, MRR) on a labeled dataset."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id is required and cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    if user_id is not None:
        from app.services.auth import require_repo_access

        verified_repos: set[str] = set()
        require_repo_access(clean_repo_id, user_id)
        verified_repos.add(clean_repo_id)
        for item in dataset:
            if item.repo_id is not None and item.repo_id != "":
                item_repo = item.repo_id.strip()
                if not item_repo:
                    raise ValueError("Target repo_id cannot be empty.")
                if item_repo not in verified_repos:
                    require_repo_access(item_repo, user_id)
                    verified_repos.add(item_repo)

    limitations: list[str] = [
        "Precision@K, Recall@K, and MRR are only computed on examples that provide ground-truth relevant_files or relevant_chunk_ids.",
    ]

    if not dataset:
        return EvalRunResponse(
            repository_id=clean_repo_id,
            search_mode=search_mode,
            top_k=top_k,
            summary=EvalRetrievalSummary(total_examples=0),
            results=[],
            limitations=limitations + ["Evaluation dataset is empty."],
        )

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)

    results: list[EvalItemResult] = []
    precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    symbol_hits: list[bool] = []
    latencies: list[float] = []
    zero_hit_count = 0
    missing_gt_count = 0

    for item in dataset:
        target_repo = (item.repo_id or clean_repo_id).strip()
        if not target_repo:
            raise ValueError("Target repo_id cannot be empty.")

        t0 = time.perf_counter()
        retrieved = search_codebase(
            query=item.query,
            repo_id=target_repo,
            top_k=top_k,
            embedding_service=embedding_service,
            vector_store=vstore,
            search_mode=search_mode,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        rel_chunk_ids = {cid.strip() for cid in item.relevant_chunk_ids if cid and cid.strip()}
        rel_files = {_norm_path(fp) for fp in item.relevant_files if fp and fp.strip()}
        has_gt = bool(rel_chunk_ids or rel_files)

        p_at_k: float | None = None
        r_at_k: float | None = None
        rr: float | None = None

        if has_gt:
            hit_flags: list[bool] = []
            matched_rel_files: set[str] = set()
            matched_rel_chunks: set[str] = set()

            for chunk in retrieved[:top_k]:
                cpath = _norm_path(chunk.file_path)
                is_hit = False
                if rel_chunk_ids and chunk.chunk_id in rel_chunk_ids:
                    is_hit = True
                    matched_rel_chunks.add(chunk.chunk_id)
                if rel_files and cpath in rel_files:
                    is_hit = True
                    matched_rel_files.add(cpath)
                hit_flags.append(is_hit)

            hits_in_k = sum(1 for h in hit_flags if h)
            p_at_k = round(hits_in_k / top_k, 4)

            if rel_chunk_ids and not rel_files:
                r_at_k = round(len(matched_rel_chunks) / len(rel_chunk_ids), 4)
            elif rel_files and not rel_chunk_ids:
                r_at_k = round(len(matched_rel_files) / len(rel_files), 4)
            else:
                total_rel = len(rel_chunk_ids) + len(rel_files)
                r_at_k = round((len(matched_rel_chunks) + len(matched_rel_files)) / total_rel, 4)

            first_rank = next((idx for idx, h in enumerate(hit_flags, start=1) if h), None)
            rr = round(1.0 / first_rank, 4) if first_rank is not None else 0.0

            if hits_in_k == 0:
                zero_hit_count += 1

            precisions.append(p_at_k)
            recalls.append(r_at_k)
            rrs.append(rr)
        else:
            missing_gt_count += 1

        sym_hit: bool | None = None
        expected_syms = [s.strip() for s in item.expected_symbols if s and s.strip()]
        if expected_syms:
            combined_text = "\n".join(
                f"{c.symbol_name or ''} {c.content}" for c in retrieved[:top_k]
            )
            sym_hit = any(
                re.search(rf"\b{re.escape(sym)}\b", combined_text) is not None
                for sym in expected_syms
            )
            symbol_hits.append(sym_hit)

        results.append(
            EvalItemResult(
                query=item.query,
                repo_id=target_repo,
                has_ground_truth=has_gt,
                precision_at_k=p_at_k,
                recall_at_k=r_at_k,
                reciprocal_rank=rr,
                symbol_hit=sym_hit,
                retrieval_latency_ms=round(latency_ms, 3),
                retrieved_count=len(retrieved),
                retrieved_files=[c.file_path for c in retrieved[:top_k]],
                retrieved_chunk_ids=[c.chunk_id for c in retrieved[:top_k]],
            )
        )

    evaluated_gt = len(precisions)
    summary = EvalRetrievalSummary(
        total_examples=len(dataset),
        evaluated_with_ground_truth=evaluated_gt,
        missing_ground_truth_count=missing_gt_count,
        precision_at_k=round(sum(precisions) / evaluated_gt, 4) if evaluated_gt else None,
        recall_at_k=round(sum(recalls) / evaluated_gt, 4) if evaluated_gt else None,
        mrr=round(sum(rrs) / evaluated_gt, 4) if evaluated_gt else None,
        symbol_hit_rate=round(sum(1 for s in symbol_hits if s) / len(symbol_hits), 4) if symbol_hits else None,
        avg_retrieval_latency_ms=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        zero_hit_count=zero_hit_count,
    )

    return EvalRunResponse(
        repository_id=clean_repo_id,
        search_mode=search_mode,
        top_k=top_k,
        summary=summary,
        results=results,
        limitations=limitations,
    )
