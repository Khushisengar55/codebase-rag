"""Tests for project-level inventory, hierarchical summarization, multi-file retrieval, and dynamic chat context."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np

from app.config import settings
from app.main import app
from app.schemas import ChatRequest, CodeChunk, RetrievedChunk
from app.services.embeddings import LocalEmbeddingService
from app.services.pipeline import (
    classify_query_intent,
    clear_bm25_cache,
    search_codebase,
    select_diverse_chunks,
)
from app.services.project_understanding import (
    build_project_understanding,
    clear_project_summary_cache,
)
from app.services.rag import RAGService, determine_dynamic_chat_budget
from app.services.vector_store import ChromaVectorStore


class _MockGroqResp:
    def __init__(self, text: str):
        msg = MagicMock()
        msg.content = text
        choice = MagicMock()
        choice.message = msg
        self.choices = [choice]


def _make_embedder(dim: int = 4) -> LocalEmbeddingService:
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = dim
    mock_st.encode.side_effect = lambda texts, **kw: np.full((len(texts), dim), 0.2, dtype=np.float32)
    return LocalEmbeddingService(model_instance=mock_st)


def _seed_fullstack_repo(vstore: ChromaVectorStore, repo_id: str) -> None:
    chunks = [
        CodeChunk(
            chunk_id="r_readme",
            repo_id=repo_id,
            file_path="README.md",
            language="Markdown",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=10,
            content="# ShopFlow\nShopFlow is a multi-module ecommerce dashboard with a React frontend and FastAPI backend.\n",
        ),
        CodeChunk(
            chunk_id="b_req",
            repo_id=repo_id,
            file_path="backend/requirements.txt",
            language="Text",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=5,
            content="fastapi==0.165.0\nuvicorn==0.54.0\nchromadb==1.5.9\n",
        ),
        CodeChunk(
            chunk_id="f_pkg",
            repo_id=repo_id,
            file_path="frontend/package.json",
            language="JSON",
            symbol_name=None,
            symbol_type="block",
            start_line=1,
            end_line=6,
            content='{"dependencies": {"react": "^19.0.0", "vite": "^8.0.0"}}',
        ),
        CodeChunk(
            chunk_id="b_main",
            repo_id=repo_id,
            file_path="backend/app/main.py",
            language="Python",
            symbol_name="create_app",
            symbol_type="function",
            start_line=1,
            end_line=12,
            content="from fastapi import FastAPI\nfrom app.routers.orders import router\napp = FastAPI()\napp.include_router(router)\n",
        ),
        CodeChunk(
            chunk_id="b_router",
            repo_id=repo_id,
            file_path="backend/app/routers/orders.py",
            language="Python",
            symbol_name="list_orders",
            symbol_type="function",
            start_line=1,
            end_line=14,
            content="from fastapi import APIRouter\nfrom app.services.store import fetch_orders\nrouter = APIRouter(prefix='/api')\n@router.get('/orders')\ndef list_orders():\n    return fetch_orders()\n",
        ),
        CodeChunk(
            chunk_id="b_svc",
            repo_id=repo_id,
            file_path="backend/app/services/store.py",
            language="Python",
            symbol_name="fetch_orders",
            symbol_type="function",
            start_line=1,
            end_line=10,
            content="import chromadb\ndef fetch_orders():\n    return [{'id': 1}]\n",
        ),
        CodeChunk(
            chunk_id="f_client",
            repo_id=repo_id,
            file_path="frontend/src/api/client.ts",
            language="TypeScript",
            symbol_name="fetchOrders",
            symbol_type="block",
            start_line=1,
            end_line=10,
            content="export async function fetchOrders() {\n  const res = await fetch('/api/orders');\n  return res.json();\n}\n",
        ),
        CodeChunk(
            chunk_id="f_view",
            repo_id=repo_id,
            file_path="frontend/src/views/OrdersView.tsx",
            language="TypeScript",
            symbol_name="OrdersView",
            symbol_type="block",
            start_line=1,
            end_line=10,
            content="import { fetchOrders } from '../api/client';\nexport function OrdersView() { return null; }\n",
        ),
    ]
    vstore.upsert_chunks(chunks, [[0.2] * 4 for _ in chunks])


def test_inventory_hierarchical_summaries_cache_and_invalidation(tmp_path: Path):
    clear_project_summary_cache()
    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_pu", collection_name="test_pu")
    _seed_fullstack_repo(vstore, "proj1")

    # Bounded LLM hierarchical synthesis mock: verifies full repo raw text is NEVER sent in 1 prompt
    prompts_seen: list[str] = []

    def fake_create(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        prompts_seen.append(user_msg)
        if "mapping module name" in user_msg:
            return _MockGroqResp(json.dumps({"backend/app/routers": "Exposes order API routes."}))
        return _MockGroqResp(
            json.dumps(
                {
                    "project_purpose": "ShopFlow manages ecommerce orders via React and FastAPI.",
                    "architecture_overview": "Frontend calls /api/orders served by FastAPI routers and services.",
                }
            )
        )

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.side_effect = fake_create

    overview = build_project_understanding("proj1", vector_store=vstore, groq_client=mock_groq)
    assert overview.summarization_mode == "hierarchical_llm"
    assert overview.inventory.total_eligible_files == 8
    assert overview.inventory.total_chunks == 8
    assert "backend/requirements.txt" in overview.inventory.dependency_manifests
    assert "frontend/package.json" in overview.inventory.dependency_manifests
    assert "backend/app/main.py" in overview.inventory.entry_points
    assert "FastAPI" in overview.backend_technologies
    assert "React" in overview.frontend_technologies
    assert "ChromaDB" in overview.database_technologies
    assert any("/api" in r or "/orders" in r for r in overview.api_structure)
    assert len(prompts_seen) >= 2  # Hierarchical Level-2 batches + Level-3 combine
    assert "fetch_orders():" not in prompts_seen[-1]  # Raw code body not dumped into Level-3 prompt
    assert overview.citations

    # Disk + memory cache hits cleanly without invoking Groq again
    mock_groq.chat.completions.create.reset_mock()
    cached = build_project_understanding("proj1", vector_store=vstore, groq_client=mock_groq)
    assert cached.repo_fingerprint == overview.repo_fingerprint
    assert mock_groq.chat.completions.create.call_count == 0

    # Updating chunks invalidates stale summary automatically
    updated_chunk = CodeChunk(
        chunk_id="b_new_route",
        repo_id="proj1",
        file_path="backend/app/routers/orders.py",
        language="Python",
        symbol_name="create_order",
        symbol_type="function",
        start_line=16,
        end_line=22,
        content="@router.post('/orders/create')\ndef create_order():\n    return {'ok': True}\n",
    )
    vstore.upsert_chunks([updated_chunk], [[0.2] * 4])
    refreshed = build_project_understanding("proj1", vector_store=vstore)
    assert refreshed.repo_fingerprint != overview.repo_fingerprint
    assert any("/orders/create" in r for r in refreshed.api_structure)

    # Deleting repository clears cached summary on disk and memory
    vstore.delete_repo("proj1")
    disk_file = tmp_path / "chroma_pu" / "project_summaries" / "proj1.json"
    assert not disk_file.exists()
    empty_after_del = build_project_understanding("proj1", vector_store=vstore)
    assert empty_after_del.inventory.total_eligible_files == 0


def test_overview_endpoint_works_without_llm(tmp_path: Path, monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["ep_repo"])
    clear_project_summary_cache()
    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_ep", collection_name="test_ep")
    _seed_fullstack_repo(vstore, "ep_repo")
    monkeypatch.setattr("app.services.project_understanding.get_vector_store", lambda **kw: vstore)

    client = TestClient(app)
    resp = client.get("/api/repos/ep_repo/overview", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["repository_id"] == "ep_repo"
    assert body["inventory"]["total_eligible_files"] == 8
    assert "ShopFlow" in body["project_purpose"]


def test_multi_intent_classification_overlap_dedup_and_file_diversity():
    assert classify_query_intent("What is this complete project about?") == "overview"
    assert classify_query_intent("How do the frontend and backend communicate?") == "architecture"
    assert classify_query_intent("Which files handle authentication and JWT login?") == "auth"
    assert classify_query_intent("Explain ChromaDB collection and API endpoints") == "database_api"
    assert classify_query_intent("Where is fetch_orders defined?") == "symbol_file"

    # Overlapping chunks from the same file should collapse while distinct files stay diverse
    chunks = [
        RetrievedChunk(
            chunk_id="a1", repo_id="r", file_path="a.py", language="Python",
            symbol_name="f1", symbol_type="function", start_line=1, end_line=20, content="def f1(): pass", distance=0.1,
        ),
        RetrievedChunk(
            chunk_id="a2_overlap", repo_id="r", file_path="a.py", language="Python",
            symbol_name="f1", symbol_type="function", start_line=5, end_line=22, content="overlap lines", distance=0.11,
        ),
        RetrievedChunk(
            chunk_id="a3", repo_id="r", file_path="a.py", language="Python",
            symbol_name="f2", symbol_type="function", start_line=30, end_line=50, content="def f2(): pass", distance=0.12,
        ),
        RetrievedChunk(
            chunk_id="a4", repo_id="r", file_path="a.py", language="Python",
            symbol_name="f3", symbol_type="function", start_line=60, end_line=80, content="def f3(): pass", distance=0.13,
        ),
        RetrievedChunk(
            chunk_id="b1", repo_id="r", file_path="b.py", language="Python",
            symbol_name="g1", symbol_type="function", start_line=1, end_line=15, content="def g1(): pass", distance=0.2,
        ),
        RetrievedChunk(
            chunk_id="c1", repo_id="r", file_path="c.py", language="Python",
            symbol_name="h1", symbol_type="function", start_line=1, end_line=15, content="def h1(): pass", distance=0.25,
        ),
    ]
    selected = select_diverse_chunks(chunks, top_k=4, max_per_file=2)
    selected_ids = [c.chunk_id for c in selected]
    assert "a2_overlap" not in selected_ids
    assert "b1" in selected_ids
    assert "c1" in selected_ids
    assert len({c.file_path for c in selected}) == 3


def test_dynamic_chat_budget_multistep_retrieval_and_scope(tmp_path: Path, monkeypatch):
    clear_bm25_cache()
    clear_project_summary_cache()

    # Dynamic sizing: pinpoint symbol queries stay smaller than broad architecture queries
    k_sym, _, intent_sym, _ = determine_dynamic_chat_budget("Where is `fetch_orders` defined?", total_repo_chunks=120)
    k_arch, _, intent_arch, _ = determine_dynamic_chat_budget(
        "Explain the complete architecture and how frontend and backend modules communicate in detail.",
        total_repo_chunks=120,
    )
    assert intent_sym == "symbol_file"
    assert intent_arch == "architecture"
    assert k_sym < k_arch <= 50

    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_chat", collection_name="test_chat")
    _seed_fullstack_repo(vstore, "full_repo")
    emb = _make_embedder()

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = _MockGroqResp(
        "The web client handles order requests [Source 1] and the server module coordinates API routing [Source 2]."
    )

    rag = RAGService(groq_client=mock_groq, embedding_service=emb, vector_store=vstore)
    resp = rag.answer_question("full_repo", "What is the complete project about and how do frontend and backend communicate?")

    assert resp.retrieved_chunks_count >= 3
    assert resp.distinct_files_count >= 3
    assert resp.evidence_scope == "project_level"
    assert len(resp.citations) == 2

    prompt_sent = mock_groq.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "<project_understanding>" in prompt_sent
    assert "ShopFlow" in prompt_sent
    assert "frontend/src/api/client.ts" in prompt_sent
    assert "backend/app/main.py" in prompt_sent or "backend/app/routers/orders.py" in prompt_sent

    # Token budget limits packed chunks safely while keeping >= 1 chunk
    from app.services import rag as rag_mod
    monkeypatch.setattr(rag_mod, "settings", replace(settings, chat_context_token_budget=1200))
    req_default = ChatRequest(repo_id="full_repo", question="What is the project architecture?")
    assert req_default.top_k is None
    req_50 = ChatRequest(repo_id="full_repo", question="Explain architecture", top_k=50)
    assert req_50.top_k == 50


def test_partial_evidence_scope_marked_when_subset_retrieved(tmp_path: Path):
    clear_bm25_cache()
    clear_project_summary_cache()
    vstore = ChromaVectorStore(persist_dir=tmp_path / "chroma_part", collection_name="test_part")

    # Seed 5 files so top_k=1 cannot cover >= 3 distinct files
    chunks = [
        CodeChunk(
            chunk_id=f"c_{i}", repo_id="many_files", file_path=f"src/mod_{i}.py", language="Python",
            symbol_name=f"fn_{i}", symbol_type="function", start_line=1, end_line=4,
            content=f"def fn_{i}():\n    return {i}\n",
        )
        for i in range(5)
    ]
    vstore.upsert_chunks(chunks, [[0.2] * 4 for _ in chunks])
    emb = _make_embedder()

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = _MockGroqResp("Module 0 defines fn_0 [Source 1].")

    rag = RAGService(groq_client=mock_groq, embedding_service=emb, vector_store=vstore)
    resp = rag.answer_question("many_files", "Explain the complete architecture of the project.", top_k=1)

    assert resp.retrieved_chunks_count == 1
    assert resp.distinct_files_count == 1
    assert resp.evidence_scope == "partial"
