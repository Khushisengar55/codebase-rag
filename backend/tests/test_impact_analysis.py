"""Unit and API tests for the Change Impact Analysis Engine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import RetrievedChunk
from app.services.impact_analysis import analyze_change_impact


class _FakeVectorStore:
    def __init__(self, chunks_by_repo: dict[str, list[RetrievedChunk]]):
        self._data = chunks_by_repo

    def get_repo_chunks(self, repo_id: str) -> list[RetrievedChunk]:
        return list(self._data.get(repo_id, []))

    def count(self, repo_id: str | None = None) -> int:
        return len(self._data.get(repo_id or "", []))

    def query(self, query_embedding, repo_id: str, top_k: int = 5):
        return list(self._data.get(repo_id, []))[:top_k]


def _chunk(
    chunk_id: str,
    repo_id: str,
    file_path: str,
    language: str,
    content: str,
    symbol_name: str | None = None,
    symbol_type: str = "block",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        language=language,
        symbol_name=symbol_name,
        symbol_type=symbol_type,
        start_line=1,
        end_line=20,
        content=content,
        distance=0.2,
    )


def test_direct_indirect_diamond_and_test_identification():
    store = _FakeVectorStore({
        "r1": [
            _chunk("c1", "r1", "core/config.py", "Python", "import os\nSettings = {}\n", "Settings", "class"),
            _chunk("c2", "r1", "services/auth.py", "Python", "from core.config import Settings\n", "login", "function"),
            _chunk("c3", "r1", "services/billing.py", "Python", "from core.config import Settings\n"),
            # Diamond: api/routes.py imports both auth and billing
            _chunk("c4", "r1", "api/routes.py", "Python", "from services.auth import login\nfrom services.billing import *\n"),
            _chunk("c5", "r1", "tests/test_routes.py", "Python", "from api.routes import *\n"),
        ]
    })

    res = analyze_change_impact("r1", changed_files=["core/config.py"], vector_store=store)
    assert res.repository_id == "r1"
    assert res.analyzed_files == ["core/config.py"]
    assert res.unknown_files == []

    direct_paths = [f.file_path for f in res.directly_affected_files]
    indirect_paths = [f.file_path for f in res.indirectly_affected_files]
    assert direct_paths == ["services/auth.py", "services/billing.py"]
    assert indirect_paths == ["api/routes.py", "tests/test_routes.py"]
    # Diamond deduplication: api/routes.py appears once
    assert len(indirect_paths) == 2

    assert res.summary.max_dependency_depth == 3
    assert res.impact_level == "high"
    assert res.affected_tests == ["tests/test_routes.py"]
    assert res.dependency_paths["tests/test_routes.py"][0] == "core/config.py"
    assert res.dependency_paths["tests/test_routes.py"][-1] == "tests/test_routes.py"
    # External 'os' excluded
    assert all("os" not in p for p in direct_paths + indirect_paths)


def test_circular_dependency_and_multiple_changed_files():
    store = _FakeVectorStore({
        "cyc": [
            _chunk("1", "cyc", "a.py", "Python", "import b\n"),
            _chunk("2", "cyc", "b.py", "Python", "import a\n"),
            _chunk("3", "cyc", "c.py", "Python", "import b\n"),
        ]
    })

    res = analyze_change_impact("cyc", changed_files=["a.py", "b.py"], vector_store=store)
    # Neither a.py nor b.py should appear as affected since both are in changed_files (depth 0)
    assert [f.file_path for f in res.directly_affected_files] == ["c.py"]
    assert res.indirectly_affected_files == []
    assert res.impact_level == "low"


def test_symbol_level_and_semantic_distinction():
    class DummyEmb:
        def embed_query(self, q: str) -> list[float]:
            return [0.1, 0.2]

    store = _FakeVectorStore({
        "sym": [
            _chunk("s1", "sym", "ml/knn.py", "Python", "class KNN:\n    def fit(self): pass\n", "KNN", "class"),
            _chunk("s2", "sym", "ml/train.py", "Python", "from ml.knn import KNN\nmodel = KNN()\n"),
            _chunk("s3", "sym", "docs/notes.py", "Python", "# mentions KNN in comment only\n"),
        ]
    })

    res = analyze_change_impact(
        "sym",
        changed_files=["ml/knn.py"],
        changed_symbols=["KNN"],
        vector_store=store,
        embedding_service=DummyEmb(),
    )
    assert len(res.directly_affected_files) == 1
    item = res.directly_affected_files[0]
    assert item.file_path == "ml/train.py"
    assert item.matched_symbols == ["KNN"]
    assert item.evidence_type == "confirmed_dependency_and_symbol"
    # docs/notes.py is NOT a static dependent, only a potential semantic reference
    assert "docs/notes.py" in res.potential_semantic_references


def test_unknown_file_empty_repo_and_isolation():
    store = _FakeVectorStore({
        "repo_x": [_chunk("x1", "repo_x", "app.py", "Python", "import secret\n")],
        "repo_y": [_chunk("y1", "repo_y", "secret.py", "Python", "X = 1\n")],
    })

    # Unknown file
    res_unk = analyze_change_impact("repo_x", changed_files=["does_not_exist.py"], vector_store=store)
    assert res_unk.analyzed_files == []
    assert res_unk.unknown_files == ["does_not_exist.py"]
    assert res_unk.summary.total_affected_files == 0

    # Isolation: changing secret.py in repo_y does not affect repo_x
    res_iso = analyze_change_impact("repo_y", changed_files=["secret.py"], vector_store=store)
    assert res_iso.summary.total_affected_files == 0

    # Empty repo
    res_empty = analyze_change_impact("empty_repo", changed_files=["app.py"], vector_store=store)
    assert res_empty.analyzed_files == []
    assert res_empty.impact_level == "low"


def test_impact_api_endpoint_and_validation(monkeypatch, create_test_user):
    _, _, headers = create_test_user(owned_repos=["api_imp"])
    store = _FakeVectorStore({
        "api_imp": [
            _chunk("1", "api_imp", "core.py", "Python", "def calc(): return 1\n", "calc", "function"),
            _chunk("2", "api_imp", "main.py", "Python", "from core import calc\ncalc()\n"),
        ]
    })
    monkeypatch.setattr(
        "app.services.impact_analysis.get_vector_store",
        lambda collection_name=None: store,
    )

    client = TestClient(app)
    resp = client.post(
        "/api/analyze/impact",
        json={"repo_id": "api_imp", "changed_files": ["core.py"]},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["repository_id"] == "api_imp"
    assert data["summary"]["direct_count"] == 1
    assert data["directly_affected_files"][0]["file_path"] == "main.py"

    # Empty changed_files rejected with 422
    bad_resp = client.post("/api/analyze/impact", json={"repo_id": "api_imp", "changed_files": []}, headers=headers)
    assert bad_resp.status_code == 422


def test_impact_api_uses_cached_embedding_provider(monkeypatch, create_test_user):
    """Verify /api/analyze/impact reuses cached embedding service for semantic references when warm."""
    _, _, headers = create_test_user(owned_repos=["cached_imp"])

    class DummyEmb:
        def embed_query(self, q: str) -> list[float]:
            return [0.2, 0.3]

    store = _FakeVectorStore({
        "cached_imp": [
            _chunk("1", "cached_imp", "core.py", "Python", "def target_fn(): pass\n", "target_fn", "function"),
            _chunk("2", "cached_imp", "notes.py", "Python", "# mentions target_fn dynamically\n"),
        ]
    })
    monkeypatch.setattr("app.services.impact_analysis.get_vector_store", lambda collection_name=None: store)
    monkeypatch.setattr("app.services.impact_analysis.get_cached_embedding_provider", lambda: DummyEmb())

    client = TestClient(app)
    resp = client.post(
        "/api/analyze/impact",
        json={"repo_id": "cached_imp", "changed_files": ["core.py"]},
        headers=headers,
    )
    assert resp.status_code == 200
    assert "notes.py" in resp.json()["potential_semantic_references"]
