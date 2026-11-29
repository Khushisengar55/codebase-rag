"""Unit tests for content-sensitive chunk IDs, key redaction, and pipeline deduplication."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from app.schemas import ProcessedFile
from app.services.chunker import generate_chunk_id
from app.services.embeddings import LocalEmbeddingService, sanitize_error_message
from app.services.pipeline import index_repository_files
from app.services.vector_store import ChromaVectorStore


def test_sanitize_error_message_redacts_api_key():
    fake_key = "gsk_FakeSecretKey1234567890abcdefghijklmn"
    err = f"API call failed with key {fake_key} & other info"
    sanitized = sanitize_error_message(err)
    assert fake_key not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized


def test_content_sensitive_chunk_id():
    """Verify that editing code changes the chunk_id even on identical line ranges."""
    id1 = generate_chunk_id(
        repo_id="test_repo",
        file_path="main.py",
        start_line=1,
        end_line=10,
        index=0,
        content="def calculate():\n    return 1\n",
    )
    id2 = generate_chunk_id(
        repo_id="test_repo",
        file_path="main.py",
        start_line=1,
        end_line=10,
        index=0,
        content="def calculate():\n    return 9999\n",
    )
    assert id1 != id2, "Chunk ID must change when content changes to guarantee re-indexing!"


def test_pipeline_skips_already_indexed_chunks(tmp_path):
    vstore = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_dedup",
    )

    repo_id = "test_repo_dedup"
    files = [
        ProcessedFile(
            file_path="main.py",
            content="def hello():\n    return 1\n",
            language="Python",
            size_bytes=25,
            start_line=1,
            end_line=2,
        )
    ]

    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = 8
    mock_st.encode.side_effect = lambda texts, **kwargs: np.full((len(texts), 8), 0.1, dtype=np.float32)

    emb_service = LocalEmbeddingService(model_instance=mock_st)

    # First run indexes the chunk
    count1, _ = index_repository_files(
        repo_id=repo_id,
        processed_files=files,
        embedding_service=emb_service,
        vector_store=vstore,
    )
    assert count1 >= 1
    assert mock_st.encode.call_count == 1

    # Second run with same files should recognize chunk is already indexed
    count2, _ = index_repository_files(
        repo_id=repo_id,
        processed_files=files,
        embedding_service=emb_service,
        vector_store=vstore,
    )
    assert count2 == count1
    assert mock_st.encode.call_count == 1  # 0 new embedding calls

    # Third run with MODIFIED content must change chunk_id and trigger re-embedding!
    modified_files = [
        ProcessedFile(
            file_path="main.py",
            content="def hello():\n    return 'changed_value'\n",
            language="Python",
            size_bytes=35,
            start_line=1,
            end_line=2,
        )
    ]
    count3, _ = index_repository_files(
        repo_id=repo_id,
        processed_files=modified_files,
        embedding_service=emb_service,
        vector_store=vstore,
    )
    # Content changed -> new chunk_id -> 1 additional embedding call executed
    assert mock_st.encode.call_count == 2
