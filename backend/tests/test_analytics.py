"""Unit and API tests for the Repository Analytics Engine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import RetrievedChunk
from app.services.analytics import compute_repository_analytics


class _FakeVectorStore:
    def __init__(self, chunks_by_repo: dict[str, list[RetrievedChunk]]):
        self._data = chunks_by_repo

    def get_repo_chunks(self, repo_id: str) -> list[RetrievedChunk]:
        return list(self._data.get(repo_id, []))


def _make_chunk(
    chunk_id: str,
    repo_id: str,
    file_path: str,
    language: str,
    symbol_type: str = "block",
    symbol_name: str | None = None,
    start_line: int = 1,
    end_line: int = 10,
    content: str = "pass",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language=language,
        symbol_name=symbol_name,
        symbol_type=symbol_type,
        start_line=start_line,
        end_line=end_line,
        content=content,
        distance=None,
    )


def test_python_and_js_ts_analytics():
    store = _FakeVectorStore({
        "repo_py": [
            _make_chunk("c1", "repo_py", "app/main.py", "Python", "function", "start_app", 1, 15),
            _make_chunk("c2", "repo_py", "app/main.py", "Python", "async_function", "lifespan", 17, 30),
            _make_chunk("c3", "repo_py", "app/service.py", "Python", "class", "RagService", 1, 50),
            _make_chunk("c4", "repo_py", "app/service.py", "Python", "method", "answer", 10, 40),
            _make_chunk("c5", "repo_py", "frontend/app.tsx", "TypeScript", "block", "app.tsx", 1, 40),
            _make_chunk("c6", "repo_py", "frontend/utils.js", "JavaScript", "block", "utils.js", 1, 20),
        ]
    })

    res = compute_repository_analytics("repo_py", vector_store=store)
    assert res.repository_id == "repo_py"
    assert res.summary.total_indexed_chunks == 6
    assert res.summary.unique_files == 4
    assert res.summary.average_chunks_per_file == 1.5
    # app/main.py: (1..15)=15 + (17..30)=14 -> 29; app/service.py: merged(1..50, 10..40)=50; tsx: 40; js: 20 => 139
    assert res.summary.total_indexed_lines == 139

    assert res.language_distribution == {"Python": 4, "TypeScript": 1, "JavaScript": 1}
    assert res.language_file_distribution == {"Python": 2, "TypeScript": 1, "JavaScript": 1}
    assert res.file_type_distribution == {".py": 2, ".tsx": 1, ".js": 1}
    assert res.symbol_counts.functions == 2
    assert res.symbol_counts.classes == 1
    assert res.symbol_counts.methods == 1
    assert res.symbol_counts.blocks == 2
    assert res.notebook_statistics.notebook_files == 0
    assert res.notebook_statistics.source_files == 4


def test_jupyter_notebook_analytics_and_overlap_dedup():
    nb_chunk_1 = (
        "# [Cell 1] (markdown)\n# Title\n\n"
        "# [Cell 2] (code)\nfrom sklearn.neighbors import KNeighborsClassifier\n"
    )
    nb_chunk_2 = (
        "# [Cell 2] (code)\nfrom sklearn.neighbors import KNeighborsClassifier\n"
        "# [Cell 3] (code)\nmodel = KNeighborsClassifier()\n"
    )
    store = _FakeVectorStore({
        "repo_nb": [
            _make_chunk("n1", "repo_nb", "ml/knn.ipynb", "Jupyter Notebook", "block", start_line=1, end_line=30, content=nb_chunk_1),
            _make_chunk("n2", "repo_nb", "ml/knn.ipynb", "Jupyter Notebook", "block", start_line=20, end_line=45, content=nb_chunk_2),
            # Duplicate chunk_id should be ignored
            _make_chunk("n2", "repo_nb", "ml/knn.ipynb", "Jupyter Notebook", "block", start_line=20, end_line=45, content=nb_chunk_2),
            _make_chunk("p1", "repo_nb", "ml/train.py", "Python", "function", "train", start_line=1, end_line=12),
        ]
    })

    res = compute_repository_analytics("repo_nb", vector_store=store)
    assert res.summary.total_indexed_chunks == 3
    assert res.summary.unique_files == 2
    # ml/knn.ipynb merged (1..30, 20..45) => 45 lines + ml/train.py 12 => 57
    assert res.summary.total_indexed_lines == 57
    assert res.notebook_statistics.notebook_files == 1
    assert res.notebook_statistics.notebook_chunks == 2
    assert res.notebook_statistics.source_files == 1
    assert res.notebook_statistics.source_chunks == 1
    assert res.notebook_statistics.notebook_code_cells == 2
    assert res.notebook_statistics.notebook_markdown_cells == 1


def test_empty_repository_analytics():
    store = _FakeVectorStore({})
    res = compute_repository_analytics("missing_repo", vector_store=store)
    assert res.repository_id == "missing_repo"
    assert res.summary.total_indexed_chunks == 0
    assert res.summary.unique_files == 0
    assert res.summary.average_chunks_per_file == 0.0
    assert res.summary.total_indexed_lines is None
    assert "indexed_chunks" in res.missing_metrics


def test_missing_metadata_and_subchunked_symbol_dedup():
    store = _FakeVectorStore({
        "repo_meta": [
            _make_chunk("m1", "repo_meta", "", "", "", None, start_line=0, end_line=0),
            _make_chunk("m2", "repo_meta", "big.py", "Python", "function", "huge_fn", start_line=-1, end_line=5),
            _make_chunk("m3", "repo_meta", "big.py", "Python", "function", "huge_fn", start_line=0, end_line=0),
        ]
    })

    res = compute_repository_analytics("repo_meta", vector_store=store)
    assert res.summary.total_indexed_chunks == 3
    assert res.summary.total_indexed_lines is None
    assert "total_indexed_lines" in res.missing_metrics
    assert "complete_file_path_metadata" in res.missing_metrics
    # Sub-chunked huge_fn in big.py should only count once in symbol_counts.functions
    assert res.symbol_counts.functions == 1
    assert res.symbol_distribution["function"] == 2


def test_top_files_ranking_and_repo_isolation():
    chunks_a = [
        _make_chunk(f"f{i}_{j}", "repo_a", f"dir/file_{i:02d}.py", "Python", "block", start_line=1, end_line=10)
        for i in range(1, 13)
        for j in range(i)
    ]
    chunks_b = [
        _make_chunk("b1", "repo_b", "secret.py", "Python", "function", "secret_fn", 1, 999),
    ]
    store = _FakeVectorStore({"repo_a": chunks_a, "repo_b": chunks_b})

    res = compute_repository_analytics("repo_a", vector_store=store)
    assert len(res.top_files) == 10
    assert res.top_files[0].file_path == "dir/file_12.py"
    assert res.top_files[0].chunk_count == 12
    assert res.top_files[-1].file_path == "dir/file_03.py"
    assert all(f.file_path != "secret.py" for f in res.top_files)


def test_analytics_api_endpoint(monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["api_repo"])
    store = _FakeVectorStore({
        "api_repo": [
            _make_chunk("a1", "api_repo", "src/app.py", "Python", "function", "run", 1, 25),
        ]
    })
    monkeypatch.setattr(
        "app.services.analytics.get_vector_store",
        lambda collection_name=None: store,
    )

    client = TestClient(app)
    resp = client.get("/api/repos/api_repo/analytics", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["repository_id"] == "api_repo"
    assert data["summary"]["total_indexed_chunks"] == 1
    assert data["summary"]["unique_files"] == 1
    assert data["summary"]["total_indexed_lines"] == 25
    assert data["symbol_counts"]["functions"] == 1
