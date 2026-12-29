"""Automated tests for the repository ingestion service.

Uses temporary fixture directories to test file filtering, path safety,
URL validation, and the ingestion pipeline — no live GitHub connection needed.
"""

import os
import tempfile
from pathlib import Path

import pytest

from app.services.ingestor import (
    validate_github_url,
    walk_and_collect,
    ingest_from_local_dir,
    _is_ignored_dir,
    _is_sensitive_file,
    _is_allowed_file,
    _is_binary_file,
    _safe_relative_path,
    ALLOWED_EXTENSIONS,
    IGNORED_DIRS,
)
from app.schemas import IngestionSummary


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    """Create a small fixture repository for testing.

    Structure:
        sample_repo/
        ├── main.py              (Python, allowed)
        ├── utils.py             (Python, allowed)
        ├── README.md            (Markdown, allowed)
        ├── config.json          (JSON, allowed)
        ├── data.csv             (CSV, allowed)
        ├── logo.png             (binary, should be ignored)
        ├── .env                 (sensitive, should be ignored)
        ├── id_rsa               (sensitive, should be ignored)
        ├── archive.zip          (unsupported extension, ignored)
        ├── node_modules/
        │   └── pkg/index.js     (ignored directory)
        ├── __pycache__/
        │   └── main.cpython-313.pyc  (ignored directory)
        ├── src/
        │   ├── app.ts           (TypeScript, allowed)
        │   └── styles.css       (CSS, allowed)
        └── Dockerfile           (allowed by filename)
    """
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    # Allowed source files
    (repo / "main.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (repo / "utils.py").write_text("# Utility functions\nimport os\n", encoding="utf-8")
    (repo / "README.md").write_text("# Sample Repo\nA test repository.\n", encoding="utf-8")
    (repo / "config.json").write_text('{"key": "value"}\n', encoding="utf-8")
    (repo / "data.csv").write_text("name,age\nAlice,30\n", encoding="utf-8")
    (repo / "Dockerfile").write_text("FROM python:3.13-slim\nCOPY . /app\n", encoding="utf-8")

    # Source in subdirectory
    src = repo / "src"
    src.mkdir()
    (src / "app.ts").write_text("const x: number = 42;\n", encoding="utf-8")
    (src / "styles.css").write_text("body { margin: 0; }\n", encoding="utf-8")

    # Binary file (PNG magic bytes + null bytes)
    (repo / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")

    # Sensitive files
    (repo / ".env").write_text("SECRET_KEY=abc123\n", encoding="utf-8")
    (repo / "id_rsa").write_text("-----BEGIN RSA PRIVATE KEY-----\nfake\n", encoding="utf-8")

    # Unsupported extension
    (repo / "archive.zip").write_bytes(b"PK\x03\x04fake_zip_content")

    # Ignored directories
    nm = repo / "node_modules" / "pkg"
    nm.mkdir(parents=True)
    (nm / "index.js").write_text("module.exports = {}\n", encoding="utf-8")

    pc = repo / "__pycache__"
    pc.mkdir()
    (pc / "main.cpython-313.pyc").write_bytes(b"\x00\x00\x00\x00compiled")

    return repo


@pytest.fixture()
def oversized_repo(tmp_path: Path) -> Path:
    """Create a repo with one file exceeding the size limit."""
    repo = tmp_path / "oversized"
    repo.mkdir()
    (repo / "small.py").write_text("x = 1\n", encoding="utf-8")
    # Create a file just over 1 KB (we'll set limit to 1000 bytes)
    (repo / "big.py").write_text("x = 1\n" * 300, encoding="utf-8")
    return repo


@pytest.fixture()
def empty_repo(tmp_path: Path) -> Path:
    """Create an empty repository directory."""
    repo = tmp_path / "empty_repo"
    repo.mkdir()
    return repo


# ---------------------------------------------------------------------------
# URL validation tests
# ---------------------------------------------------------------------------

class TestValidateGithubUrl:

    def test_valid_url_with_git_suffix(self):
        result = validate_github_url("https://github.com/user/repo.git")
        assert result == "https://github.com/user/repo.git"

    def test_valid_url_without_git_suffix(self):
        result = validate_github_url("https://github.com/user/repo")
        assert result == "https://github.com/user/repo.git"

    def test_valid_url_with_trailing_slash(self):
        result = validate_github_url("https://github.com/user/repo/")
        assert result == "https://github.com/user/repo.git"

    def test_valid_url_whitespace_stripped(self):
        result = validate_github_url("  https://github.com/user/repo.git  ")
        assert result == "https://github.com/user/repo.git"

    def test_valid_url_with_hyphens_dots_underscores(self):
        result = validate_github_url("https://github.com/my-user/my_repo.v2.git")
        assert result == "https://github.com/my-user/my_repo.v2.git"

    def test_empty_url_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            validate_github_url("")

    def test_http_url_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("http://github.com/user/repo.git")

    def test_ssh_url_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("git@github.com:user/repo.git")

    def test_non_github_url_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("https://gitlab.com/user/repo.git")

    def test_local_path_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("/tmp/some/repo")

    def test_malicious_url_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("https://github.com/user/repo; rm -rf /")

    def test_url_with_subpath_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            validate_github_url("https://github.com/user/repo/tree/main")


# ---------------------------------------------------------------------------
# Directory ignore tests
# ---------------------------------------------------------------------------

class TestIsIgnoredDir:

    def test_node_modules_ignored(self):
        assert _is_ignored_dir("node_modules") is True

    def test_venv_ignored(self):
        assert _is_ignored_dir("venv") is True

    def test_pycache_ignored(self):
        assert _is_ignored_dir("__pycache__") is True

    def test_git_ignored(self):
        assert _is_ignored_dir(".git") is True

    def test_dist_ignored(self):
        assert _is_ignored_dir("dist") is True

    def test_build_ignored(self):
        assert _is_ignored_dir("build") is True

    def test_src_not_ignored(self):
        assert _is_ignored_dir("src") is False

    def test_app_not_ignored(self):
        assert _is_ignored_dir("app") is False

    def test_egg_info_suffix_ignored(self):
        assert _is_ignored_dir("mypackage.egg-info") is True


# ---------------------------------------------------------------------------
# File filtering tests
# ---------------------------------------------------------------------------

class TestFileFiltering:

    def test_python_allowed(self):
        from pathlib import PurePosixPath
        assert _is_allowed_file(PurePosixPath("main.py")) is True

    def test_typescript_allowed(self):
        from pathlib import PurePosixPath
        assert _is_allowed_file(PurePosixPath("app.tsx")) is True

    def test_png_not_allowed(self):
        from pathlib import PurePosixPath
        assert _is_allowed_file(PurePosixPath("logo.png")) is False

    def test_zip_not_allowed(self):
        from pathlib import PurePosixPath
        assert _is_allowed_file(PurePosixPath("archive.zip")) is False

    def test_dockerfile_allowed_by_name(self):
        from pathlib import PurePosixPath
        assert _is_allowed_file(PurePosixPath("Dockerfile")) is True

    def test_env_is_sensitive(self):
        from pathlib import PurePosixPath
        assert _is_sensitive_file(PurePosixPath(".env")) is True

    def test_id_rsa_is_sensitive(self):
        from pathlib import PurePosixPath
        assert _is_sensitive_file(PurePosixPath("id_rsa")) is True

    def test_pem_is_sensitive(self):
        from pathlib import PurePosixPath
        assert _is_sensitive_file(PurePosixPath("server.pem")) is True

    def test_regular_py_not_sensitive(self):
        from pathlib import PurePosixPath
        assert _is_sensitive_file(PurePosixPath("main.py")) is False


# ---------------------------------------------------------------------------
# Binary detection tests
# ---------------------------------------------------------------------------

class TestBinaryDetection:

    def test_text_file_not_binary(self, tmp_path: Path):
        f = tmp_path / "text.py"
        f.write_text("print('hello')\n")
        assert _is_binary_file(f) is False

    def test_binary_file_detected(self, tmp_path: Path):
        f = tmp_path / "binary.dat"
        f.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
        assert _is_binary_file(f) is True


# ---------------------------------------------------------------------------
# Path safety tests
# ---------------------------------------------------------------------------

class TestSafeRelativePath:

    def test_normal_path(self, tmp_path: Path):
        f = tmp_path / "src" / "main.py"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x = 1")
        result = _safe_relative_path(tmp_path, f)
        assert result is not None
        assert str(result) == "src/main.py"

    def test_traversal_blocked(self, tmp_path: Path):
        # Create a file outside the root
        outside = tmp_path.parent / "outside.txt"
        try:
            outside.write_text("bad")
            result = _safe_relative_path(tmp_path, outside)
            assert result is None
        finally:
            outside.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Walk and collect tests (fixture-based)
# ---------------------------------------------------------------------------

class TestWalkAndCollect:

    def test_sample_repo_counts(self, sample_repo: Path):
        files, summary = walk_and_collect(sample_repo)
        # Should process: main.py, utils.py, README.md, config.json,
        #                 data.csv, Dockerfile, src/app.ts, src/styles.css = 8
        assert summary.files_processed == 8
        # Ignored: logo.png (binary), .env, id_rsa, archive.zip,
        #          node_modules/pkg/index.js (pruned dir doesn't count),
        #          __pycache__/main.cpython-313.pyc (pruned dir doesn't count)
        # total_files_discovered counts only files in NON-pruned dirs
        assert summary.total_files_discovered >= 8
        assert summary.ignored_files >= 2  # at least .env, id_rsa
        assert len(files) == 8

    def test_language_detection(self, sample_repo: Path):
        files, summary = walk_and_collect(sample_repo)
        assert summary.language_counts.get("Python") == 2
        assert summary.language_counts.get("TypeScript") == 1
        assert summary.language_counts.get("CSS") == 1
        assert summary.language_counts.get("Markdown") == 1

    def test_file_paths_are_posix(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        for f in files:
            assert "\\" not in f.file_path, f"Backslash in path: {f.file_path}"
            assert not f.file_path.startswith("/"), f"Absolute path: {f.file_path}"

    def test_file_content_preserved(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        main_files = [f for f in files if f.file_path == "main.py"]
        assert len(main_files) == 1
        assert "def hello():" in main_files[0].content

    def test_node_modules_excluded(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        paths = [f.file_path for f in files]
        assert all("node_modules" not in p for p in paths)

    def test_pycache_excluded(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        paths = [f.file_path for f in files]
        assert all("__pycache__" not in p for p in paths)

    def test_env_file_excluded(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        paths = [f.file_path for f in files]
        assert ".env" not in paths

    def test_binary_file_excluded(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        paths = [f.file_path for f in files]
        assert "logo.png" not in paths

    def test_oversized_file_excluded(self, oversized_repo: Path):
        files, summary = walk_and_collect(oversized_repo, max_file_size=1000)
        paths = [f.file_path for f in files]
        assert "small.py" in paths
        assert "big.py" not in paths
        assert summary.files_processed == 1

    def test_empty_repo(self, empty_repo: Path):
        files, summary = walk_and_collect(empty_repo)
        assert summary.total_files_discovered == 0
        assert summary.files_processed == 0
        assert len(files) == 0

    def test_line_numbers(self, sample_repo: Path):
        files, _ = walk_and_collect(sample_repo)
        main_files = [f for f in files if f.file_path == "main.py"]
        assert len(main_files) == 1
        assert main_files[0].start_line == 1
        assert main_files[0].end_line == 2  # 2 lines


# ---------------------------------------------------------------------------
# Ingest from local dir tests
# ---------------------------------------------------------------------------

class TestIngestFromLocalDir:

    def test_returns_summary_and_files(self, sample_repo: Path):
        summary, files = ingest_from_local_dir(sample_repo)
        assert summary.status == "completed"
        assert len(summary.repo_id) == 12
        assert summary.files_processed == 8
        assert len(files) == 8

    def test_repo_id_is_unique(self, sample_repo: Path):
        s1, _ = ingest_from_local_dir(sample_repo)
        s2, _ = ingest_from_local_dir(sample_repo)
        assert s1.repo_id != s2.repo_id


# ---------------------------------------------------------------------------
# App route and endpoint handler tests
# ---------------------------------------------------------------------------

def test_ingest_route_registered():
    """Verify POST /api/ingest is registered on the app."""
    from app.main import app

    routes = []
    for r in app.routes:
        if hasattr(r, "path"):
            routes.append((r.path, getattr(r, "methods", set())))
        elif hasattr(r, "original_router"):
            for sub_r in r.original_router.routes:
                if hasattr(sub_r, "path"):
                    routes.append((sub_r.path, getattr(sub_r, "methods", set())))

    ingest_routes = [(p, m) for p, m in routes if p == "/api/ingest"]
    assert len(ingest_routes) == 1
    assert "POST" in ingest_routes[0][1]


def test_ingest_endpoint_handler_invalid_url(auth_user):
    """Verify ingest_repo raises HTTPException(400) on malformed URL."""
    from fastapi import HTTPException
    from app.routers.ingest import ingest_repo
    from app.schemas import IngestRequest

    user, _, _ = auth_user
    with pytest.raises(HTTPException) as exc_info:
        ingest_repo(IngestRequest(repo_url="not-a-valid-url"), current_user=user)
    assert exc_info.value.status_code == 400
    assert "Invalid GitHub URL" in exc_info.value.detail


def test_ingest_endpoint_handler_success(monkeypatch, auth_user):
    """Verify ingest_repo returns IngestionSummary on success."""
    from app.routers.ingest import ingest_repo
    from app.schemas import IngestRequest

    user, _, _ = auth_user
    mock_summary = IngestionSummary(
        repo_id="test12345678",
        repo_url="https://github.com/user/repo.git",
        total_files_discovered=10,
        supported_files=8,
        ignored_files=2,
        files_processed=8,
        language_counts={"Python": 8},
        status="completed",
    )

    monkeypatch.setattr(
        "app.routers.ingest.schedule_ingestion",
        lambda url, *args, **kwargs: mock_summary,
    )

    result = ingest_repo(IngestRequest(repo_url="https://github.com/user/repo.git"), current_user=user)
    assert result.repo_id == "test12345678"
    assert result.status == "completed"
    assert result.files_processed == 8


def test_ipynb_extraction_code_markdown_and_strip_outputs(tmp_path):
    """Verify .ipynb parsing extracts code/markdown cells and strips outputs/base64."""
    import json
    from app.services.ingestor import walk_and_collect

    nb_data = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# KNN Classifier\n", "This notebook implements KNN."],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {"collapsed": False},
                "outputs": [
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ",
                            "text/plain": ["<Figure size 640x480>"],
                        },
                    },
                    {"output_type": "stream", "text": ["Accuracy: 0.95\n"]},
                ],
                "source": [
                    "from sklearn.neighbors import KNeighborsClassifier\n",
                    "model = KNeighborsClassifier(n_neighbors=3)\n",
                ],
            },
            {
                "cell_type": "raw",
                "metadata": {},
                "source": ["raw cell should be ignored"],
            },
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = tmp_path / "ml" / "knn_demo.ipynb"
    nb_path.parent.mkdir(parents=True)
    nb_path.write_text(json.dumps(nb_data), encoding="utf-8")

    files, summary = walk_and_collect(tmp_path)
    assert summary.files_processed == 1
    assert summary.language_counts.get("Jupyter Notebook") == 1
    assert len(files) == 1

    pf = files[0]
    assert pf.file_path == "ml/knn_demo.ipynb"
    assert pf.language == "Jupyter Notebook"
    assert "# [Cell 1] (markdown)" in pf.content
    assert "# KNN Classifier" in pf.content
    assert "# [Cell 2] (code)" in pf.content
    assert "KNeighborsClassifier(n_neighbors=3)" in pf.content
    assert "raw cell should be ignored" not in pf.content
    assert "Accuracy: 0.95" not in pf.content
    assert "iVBORw0KGgo" not in pf.content
    assert "kernelspec" not in pf.content


def test_ipynb_checkpoints_ignored_and_malformed_handled(tmp_path):
    """Verify .ipynb_checkpoints are ignored and malformed .ipynb files do not crash."""
    import json
    from app.services.ingestor import walk_and_collect

    ckpt_dir = tmp_path / ".ipynb_checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "demo-checkpoint.ipynb").write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["x = 1"]}]}),
        encoding="utf-8",
    )

    (tmp_path / "broken.ipynb").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "good.py").write_text("def ok():\n    return True\n", encoding="utf-8")

    files, summary = walk_and_collect(tmp_path)
    paths = [f.file_path for f in files]
    assert "good.py" in paths
    assert "broken.ipynb" not in paths
    assert all(".ipynb_checkpoints" not in p for p in paths)
    assert summary.files_processed == 1


def test_ipynb_citation_metadata_and_chunking(tmp_path):
    """Verify .ipynb files chunk cleanly with path, cell headers, and valid line ranges."""
    import json
    from app.services.chunker import chunk_processed_files
    from app.services.ingestor import ingest_from_local_dir

    nb_data = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Intro\n", "Line 2"]},
            {"cell_type": "code", "source": ["def knn_predict(x):\n", "    return x\n"]},
        ],
        "nbformat": 4,
    }
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "predict.ipynb").write_text(
        json.dumps(nb_data), encoding="utf-8"
    )

    summary, files = ingest_from_local_dir(tmp_path, auto_index=False)
    assert summary.files_processed == 1
    assert len(files) == 1

    chunks = chunk_processed_files(files, repo_id="nbtest123456")
    assert len(chunks) >= 1
    chunk = chunks[0]
    assert chunk.file_path == "notebooks/predict.ipynb"
    assert chunk.language == "Jupyter Notebook"
    assert chunk.start_line == 1
    assert chunk.end_line >= chunk.start_line
    assert "[Cell 1] (markdown)" in chunk.content
    assert "[Cell 2] (code)" in chunk.content


def test_xml_filtering_haar_and_small_config(tmp_path):
    """Verify Haar Cascade / large XMLs are excluded while small XML configs are kept."""
    from app.services.ingestor import walk_and_collect

    (tmp_path / "haarcascade_frontalface_default.xml").write_text(
        "<opencv_storage><cascade></cascade></opencv_storage>", encoding="utf-8"
    )
    (tmp_path / "custom_haar.xml").write_text(
        "<opencv_storage><rects><_>1 2 3 4</_></rects></opencv_storage>",
        encoding="utf-8",
    )
    (tmp_path / "large_data.xml").write_text(
        "<root>" + ("x" * 60000) + "</root>", encoding="utf-8"
    )
    (tmp_path / "pom.xml").write_text(
        "<project><modelVersion>4.0.0</modelVersion></project>", encoding="utf-8"
    )

    files, summary = walk_and_collect(tmp_path)
    paths = [f.file_path for f in files]
    assert paths == ["pom.xml"]
    assert summary.ignored_files == 3


def test_csv_filtering_policy(tmp_path):
    """Verify small structured CSVs are kept while large raw CSV datasets are excluded."""
    from app.services.ingestor import walk_and_collect

    (tmp_path / "labels.csv").write_text(
        "id,label\n1,cat\n2,dog\n", encoding="utf-8"
    )
    (tmp_path / "many_rows.csv").write_text(
        "a,b\n" + "".join(f"{i},{i*2}\n" for i in range(60)), encoding="utf-8"
    )
    (tmp_path / "wide_bytes.csv").write_text(
        "col1,col2\n" + ("val," * 2000) + "end\n", encoding="utf-8"
    )

    files, summary = walk_and_collect(tmp_path)
    paths = [f.file_path for f in files]
    assert paths == ["labels.csv"]
    assert summary.ignored_files == 2
