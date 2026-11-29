"""Automated tests for the Code Parsing and Chunking Engine (Phase 3)."""

import pytest

from app.schemas import ProcessedFile, CodeChunk
from app.services.chunker import (
    chunk_file,
    chunk_by_lines,
    chunk_python_ast,
    chunk_processed_files,
    generate_chunk_id,
)


# ---------------------------------------------------------------------------
# Test Python AST: Top-level functions
# ---------------------------------------------------------------------------

class TestPythonFunctions:

    def test_single_function(self):
        code = (
            "def add(a: int, b: int) -> int:\n"
            "    \"\"\"Add two numbers.\"\"\"\n"
            "    return a + b\n"
        )
        chunks = chunk_file("math_utils.py", code, "Python", "repo123")
        assert len(chunks) == 1
        c = chunks[0]
        assert c.symbol_name == "add"
        assert c.symbol_type == "function"
        assert c.start_line == 1
        assert c.end_line == 3
        assert c.repo_id == "repo123"
        assert c.file_path == "math_utils.py"
        assert "def add" in c.content
        assert "return a + b" in c.content

    def test_async_function(self):
        code = (
            "async def fetch_data(url: str):\n"
            "    return {'status': 'ok'}\n"
        )
        chunks = chunk_file("network.py", code, "Python", "repo123")
        assert len(chunks) == 1
        c = chunks[0]
        assert c.symbol_name == "fetch_data"
        assert c.symbol_type == "async_function"
        assert c.start_line == 1
        assert c.end_line == 2

    def test_decorated_function_includes_decorator(self):
        code = (
            "@app.get('/items')\n"
            "@auth_required\n"
            "def get_items():\n"
            "    return []\n"
        )
        chunks = chunk_file("api.py", code, "Python", "repo123")
        assert len(chunks) == 1
        c = chunks[0]
        assert c.symbol_name == "get_items"
        assert c.start_line == 1  # decorator begins on line 1
        assert c.end_line == 4
        assert "@app.get('/items')" in c.content

    def test_multiple_top_level_functions(self):
        code = (
            "def foo():\n"
            "    return 1\n"
            "\n"
            "def bar():\n"
            "    return 2\n"
        )
        chunks = chunk_file("utils.py", code, "Python", "repo123")
        names = [c.symbol_name for c in chunks]
        assert "foo" in names
        assert "bar" in names


# ---------------------------------------------------------------------------
# Test Python AST: Classes and Methods
# ---------------------------------------------------------------------------

class TestPythonClassesAndMethods:

    def test_class_with_methods(self):
        code = (
            "class Calculator:\n"
            "    \"\"\"A simple calculator.\"\"\"\n"
            "    base_value = 0\n"
            "\n"
            "    def add(self, x):\n"
            "        return x + self.base_value\n"
            "\n"
            "    def multiply(self, x, y):\n"
            "        return x * y\n"
        )
        chunks = chunk_file("calc.py", code, "Python", "repo123")
        assert len(chunks) >= 2

        # Verify class header chunk
        class_chunk = [c for c in chunks if c.symbol_type == "class"][0]
        assert class_chunk.symbol_name == "Calculator"
        assert class_chunk.start_line == 1
        assert "class Calculator:" in class_chunk.content
        assert "base_value = 0" in class_chunk.content

        # Verify method chunks
        method_names = [c.symbol_name for c in chunks if c.symbol_type == "method"]
        assert "Calculator.add" in method_names
        assert "Calculator.multiply" in method_names

        add_chunk = [c for c in chunks if c.symbol_name == "Calculator.add"][0]
        assert "def add(self, x):" in add_chunk.content
        assert add_chunk.start_line == 5
        assert add_chunk.end_line == 6

    def test_class_without_methods(self):
        code = (
            "class Config:\n"
            "    host = 'localhost'\n"
            "    port = 8000\n"
        )
        chunks = chunk_file("config.py", code, "Python", "repo123")
        assert len(chunks) == 1
        assert chunks[0].symbol_name == "Config"
        assert chunks[0].symbol_type == "class"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 3


# ---------------------------------------------------------------------------
# Test Python AST: Nested Functions and Scope
# ---------------------------------------------------------------------------

class TestPythonNestedFunctions:

    def test_nested_function_not_duplicated(self):
        code = (
            "def outer(x: int) -> int:\n"
            "    def inner(y: int) -> int:\n"
            "        return y * 2\n"
            "    return inner(x) + 1\n"
        )
        chunks = chunk_file("nested.py", code, "Python", "repo123")
        # Should only produce 1 chunk for outer; inner should not be an extra standalone chunk
        assert len(chunks) == 1
        assert chunks[0].symbol_name == "outer"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 4
        assert "def inner" in chunks[0].content


# ---------------------------------------------------------------------------
# Test Python AST: Module-level statements
# ---------------------------------------------------------------------------

class TestPythonModuleCode:

    def test_imports_and_globals_preserved(self):
        code = (
            "import os\n"
            "import sys\n"
            "\n"
            "GLOBAL_CONST = 42\n"
            "\n"
            "def helper():\n"
            "    return GLOBAL_CONST\n"
        )
        chunks = chunk_file("script.py", code, "Python", "repo123")
        # Should have a module chunk for lines 1-4 and a function chunk for helper
        assert len(chunks) == 2
        mod_chunk = [c for c in chunks if c.symbol_type == "module"][0]
        assert mod_chunk.start_line == 1
        assert mod_chunk.end_line == 4
        assert "import os" in mod_chunk.content
        assert "GLOBAL_CONST = 42" in mod_chunk.content

        fn_chunk = [c for c in chunks if c.symbol_type == "function"][0]
        assert fn_chunk.symbol_name == "helper"


# ---------------------------------------------------------------------------
# Test Python Syntax Error Fallback
# ---------------------------------------------------------------------------

class TestPythonSyntaxErrorFallback:

    def test_syntax_error_falls_back_to_line_chunking(self):
        # Deliberately broken Python code
        broken_code = (
            "def broken_function(\n"
            "    this is invalid python syntax %%% ^^^ &\n"
            "return 42\n"
        )
        chunks = chunk_file("broken.py", broken_code, "Python", "repo123")
        # Must not raise an exception; must return line-based chunk
        assert len(chunks) >= 1
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 3
        assert "broken_function" in chunks[0].content


# ---------------------------------------------------------------------------
# Test Non-Python files (Line-based with overlap)
# ---------------------------------------------------------------------------

class TestNonPythonChunking:

    def test_small_typescript_file(self):
        code = (
            "interface User {\n"
            "  id: string;\n"
            "  name: string;\n"
            "}\n"
            "export const getUser = (id: string): User => ({ id, name: 'Alice' });\n"
        )
        chunks = chunk_file("user.ts", code, "TypeScript", "repo123", max_lines=10)
        assert len(chunks) == 1
        assert chunks[0].language == "TypeScript"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 5
        assert chunks[0].symbol_type == "block"

    def test_multiline_sliding_window_with_overlap(self):
        # 100 lines of code
        lines = [f"const line_{i} = {i};\n" for i in range(1, 101)]
        code = "".join(lines)
        chunks = chunk_file("large.js", code, "JavaScript", "repo123", max_lines=40, overlap_lines=10)

        assert len(chunks) > 1
        # First chunk: 1 to 40
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 40

        # Step size = 40 - 10 = 30
        # Second chunk: 31 to 70 (overlap lines 31-40)
        assert chunks[1].start_line == 31
        assert chunks[1].end_line == 70

        # Last chunk covers up to line 100
        assert chunks[-1].end_line == 100

    def test_zero_line_loss_in_non_python(self):
        # Verify every line from 1 to 80 is covered by at least one chunk
        lines = [f"line {i}\n" for i in range(1, 81)]
        code = "".join(lines)
        chunks = chunk_file("data.json", code, "JSON", "repo123", max_lines=30, overlap_lines=10)

        covered_lines = set()
        for c in chunks:
            covered_lines.update(range(c.start_line, c.end_line + 1))

        assert covered_lines == set(range(1, 81))

    def test_markdown_documentation_chunking(self):
        doc = (
            "# Title\n"
            "## Section 1\n"
            "Some documentation text here.\n"
        )
        chunks = chunk_file("README.md", doc, "Markdown", "repo123")
        assert len(chunks) == 1
        assert chunks[0].language == "Markdown"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 3


# ---------------------------------------------------------------------------
# Test Oversized Python AST nodes sub-chunking
# ---------------------------------------------------------------------------

class TestOversizedPythonASTNodes:

    def test_long_function_is_subchunked_with_overlap(self):
        # Function with 80 lines, max_lines=30, overlap=10
        fn_lines = ["def massive_function():\n"] + [f"    x_{i} = {i}\n" for i in range(1, 80)]
        code = "".join(fn_lines)
        chunks = chunk_file("big.py", code, "Python", "repo123", max_lines=30, overlap_lines=10)

        assert len(chunks) > 1
        for c in chunks:
            assert c.symbol_name == "massive_function"
            assert c.symbol_type == "function"
            assert c.start_line >= 1
            assert c.end_line <= 80

        # Ensure no lines lost across sub-chunks
        covered = set()
        for c in chunks:
            covered.update(range(c.start_line, c.end_line + 1))
        assert covered == set(range(1, 81))


# ---------------------------------------------------------------------------
# Test Edge Cases: Empty files and Whitespace
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_empty_string(self):
        chunks = chunk_file("empty.py", "", "Python", "repo123")
        assert chunks == []

    def test_whitespace_only(self):
        chunks = chunk_file("spaces.py", "   \n\n\t  \n", "Python", "repo123")
        assert chunks == []

    def test_empty_non_python(self):
        chunks = chunk_file("empty.ts", "", "TypeScript", "repo123")
        assert chunks == []

    def test_repo_id_preservation(self):
        code = "def f():\n    pass\n"
        chunks = chunk_file("f.py", code, "Python", "my-repo-id-456")
        assert len(chunks) == 1
        assert chunks[0].repo_id == "my-repo-id-456"
        assert chunks[0].chunk_id.startswith("my-repo-id-456_")


# ---------------------------------------------------------------------------
# Test Batch Processing: chunk_processed_files
# ---------------------------------------------------------------------------

class TestBatchChunking:

    def test_chunk_processed_files(self):
        files = [
            ProcessedFile(
                file_path="main.py",
                content="def run():\n    print('start')\n",
                language="Python",
                size_bytes=30,
                start_line=1,
                end_line=2,
            ),
            ProcessedFile(
                file_path="src/app.ts",
                content="const port = 3000;\n",
                language="TypeScript",
                size_bytes=20,
                start_line=1,
                end_line=1,
            ),
        ]
        chunks = chunk_processed_files(files, repo_id="batch_repo")
        assert len(chunks) == 2
        paths = [c.file_path for c in chunks]
        assert "main.py" in paths
        assert "src/app.ts" in paths
        assert all(c.repo_id == "batch_repo" for c in chunks)
