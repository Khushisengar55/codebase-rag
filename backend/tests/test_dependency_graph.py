"""Unit and API tests for the Static Dependency Graph Engine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import RetrievedChunk
from app.services.dependency_graph import build_dependency_graph


class _FakeVectorStore:
    def __init__(self, chunks_by_repo: dict[str, list[RetrievedChunk]]):
        self._data = chunks_by_repo

    def get_repo_chunks(self, repo_id: str) -> list[RetrievedChunk]:
        return list(self._data.get(repo_id, []))


def _chunk(
    chunk_id: str,
    repo_id: str,
    file_path: str,
    language: str,
    content: str,
    start_line: int = 1,
    end_line: int = 20,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language=language,
        symbol_name=None,
        symbol_type="block",
        start_line=start_line,
        end_line=end_line,
        content=content,
        distance=None,
    )


def test_python_absolute_and_relative_imports_with_external_and_unresolved():
    store = _FakeVectorStore({
        "py_repo": [
            _chunk(
                "c1",
                "py_repo",
                "app/main.py",
                "Python",
                "import fastapi\nfrom app.services.rag import answer\nfrom . import config\n",
            ),
            _chunk(
                "c2",
                "py_repo",
                "app/config.py",
                "Python",
                "import os\n",
            ),
            _chunk(
                "c3",
                "py_repo",
                "app/services/rag.py",
                "Python",
                "from ..config import settings\nfrom .missing_mod import helper\nimport groq\n",
            ),
        ]
    })

    graph = build_dependency_graph("py_repo", vector_store=store)
    assert graph.repository_id == "py_repo"
    assert graph.summary.internal_nodes == 3
    assert graph.summary.external_nodes == 3  # fastapi, os, groq
    assert graph.summary.internal_dependencies == 3
    assert graph.summary.external_dependencies == 3
    assert graph.summary.circular_dependency_count == 0
    assert graph.summary.unresolved_import_count == 1
    assert graph.unresolved_imports[0].source_file == "app/services/rag.py"
    assert ".missing_mod" in graph.unresolved_imports[0].specifier

    edge_pairs = {(e.source, e.target, e.edge_type) for e in graph.edges}
    assert ("file:app/main.py", "file:app/services/rag.py", "internal") in edge_pairs
    assert ("file:app/main.py", "file:app/config.py", "internal") in edge_pairs
    assert ("file:app/services/rag.py", "file:app/config.py", "internal") in edge_pairs
    assert ("file:app/main.py", "ext:fastapi", "external") in edge_pairs
    assert ("file:app/services/rag.py", "ext:groq", "external") in edge_pairs

    node_map = {n.id: n for n in graph.nodes}
    assert node_map["file:app/config.py"].in_degree == 2
    assert node_map["file:app/main.py"].internal_dependency_count == 2
    assert node_map["file:app/main.py"].external_dependency_count == 1


def test_js_ts_imports_extension_resolution_and_comment_filtering():
    store = _FakeVectorStore({
        "js_repo": [
            _chunk(
                "j1",
                "js_repo",
                "src/App.tsx",
                "TypeScript",
                (
                    "// import FakeComment from './fake';\n"
                    "/* export * from './block_comment'; */\n"
                    "import React from 'react';\n"
                    "import { apiClient } from './api/client';\n"
                    "export { Header } from './components';\n"
                    "import missing from './doesNotExist';\n"
                    "const s = \"import notAnImport from './nope'\";\n"
                ),
            ),
            _chunk("j2", "js_repo", "src/api/client.ts", "TypeScript", "export const apiClient = {};\n"),
            _chunk("j3", "js_repo", "src/components/index.tsx", "TypeScript", "export const Header = () => null;\n"),
        ]
    })

    graph = build_dependency_graph("js_repo", vector_store=store)
    edge_pairs = {(e.source, e.target, e.edge_type) for e in graph.edges}
    assert ("file:src/App.tsx", "file:src/api/client.ts", "internal") in edge_pairs
    assert ("file:src/App.tsx", "file:src/components/index.tsx", "internal") in edge_pairs
    assert ("file:src/App.tsx", "ext:react", "external") in edge_pairs
    assert len(edge_pairs) == 3
    assert graph.summary.unresolved_import_count == 1
    assert graph.unresolved_imports[0].specifier == "./doesNotExist"


def test_circular_dependencies_and_duplicate_edge_dedup():
    store = _FakeVectorStore({
        "cyc_repo": [
            # Cycle: a.py -> b.py -> a.py (plus duplicate import in overlapping chunk)
            _chunk("c1", "cyc_repo", "a.py", "Python", "import b\nimport c\n", 1, 10),
            _chunk("c2", "cyc_repo", "a.py", "Python", "import b\n", 5, 15),
            _chunk("c3", "cyc_repo", "b.py", "Python", "import a\nimport c\n", 1, 10),
            # c.py is imported by both a.py and b.py (not part of cycle)
            _chunk("c4", "cyc_repo", "c.py", "Python", "X = 1\n", 1, 5),
        ]
    })

    graph = build_dependency_graph("cyc_repo", vector_store=store)
    assert graph.summary.circular_dependency_count == 1
    assert graph.circular_dependencies == [["a.py", "b.py"]]

    # Duplicate edge a.py -> b.py across overlapping chunks must be deduplicated
    a_to_b = [e for e in graph.edges if e.source == "file:a.py" and e.target == "file:b.py"]
    assert len(a_to_b) == 1


def test_empty_repo_and_isolation():
    store = _FakeVectorStore({
        "repo_1": [_chunk("r1", "repo_1", "main.py", "Python", "import secret_other\n")],
        "repo_2": [_chunk("r2", "repo_2", "secret_other.py", "Python", "X = 1\n")],
    })

    empty_graph = build_dependency_graph("no_such_repo", vector_store=store)
    assert empty_graph.nodes == []
    assert empty_graph.edges == []
    assert empty_graph.summary.total_nodes == 0

    g1 = build_dependency_graph("repo_1", vector_store=store)
    assert all(n.file_path != "secret_other.py" for n in g1.nodes)
    assert g1.summary.internal_dependencies == 0
    assert g1.summary.external_dependencies == 1


def test_graph_api_endpoint(monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["api_graph"])
    store = _FakeVectorStore({
        "api_graph": [
            _chunk("a1", "api_graph", "main.py", "Python", "import helper\n"),
            _chunk("a2", "api_graph", "helper.py", "Python", "def f(): pass\n"),
        ]
    })
    monkeypatch.setattr(
        "app.services.dependency_graph.get_vector_store",
        lambda collection_name=None: store,
    )

    client = TestClient(app)
    resp = client.get("/api/repos/api_graph/graph", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["repository_id"] == "api_graph"
    assert data["summary"]["internal_dependencies"] == 1
    assert data["summary"]["circular_dependency_count"] == 0
