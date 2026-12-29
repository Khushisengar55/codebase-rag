"""Add PostgreSQL tables for persistent ingestion jobs and resumable upload sessions.

Revision ID: 20261228_0003
Revises: 20261228_0002
Create Date: 2026-12-28 19:30:00+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261228_0003"
down_revision: Union[str, Sequence[str], None] = "20261228_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ingestion_jobs",
        sa.Column("repo_id", sa.String(length=128), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("repo_url", sa.Text(), nullable=False),
        sa.Column("source_mode", sa.String(length=32), nullable=False, server_default=sa.text("'github'")),
        sa.Column("status", sa.String(length=32), nullable=False, server_default=sa.text("'queued'")),
        sa.Column("current_stage", sa.String(length=32), nullable=False, server_default=sa.text("'queued'")),
        sa.Column("progress_percentage", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("processed_files", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("total_files", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("processed_chunks", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("total_chunks", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("indexed_chunks", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("summary_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_ingestion_jobs_user_status", "ingestion_jobs", ["user_id", "status"])
    op.create_index("idx_ingestion_jobs_status", "ingestion_jobs", ["status"])

    op.create_table(
        "upload_sessions",
        sa.Column("session_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("repo_id", sa.String(length=128), nullable=True),
        sa.Column("folder_name", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default=sa.text("'open'")),
        sa.Column("recoverable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "recovery_status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'recoverable'"),
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("tmp_dir", sa.Text(), nullable=False),
        sa.Column("expected_total_files", sa.Integer(), nullable=False),
        sa.Column("expected_total_bytes", sa.BigInteger(), nullable=False),
        sa.Column("uploaded_files_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("staged_files_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("ignored_files_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("uploaded_bytes", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_batch_files", sa.Integer(), nullable=False),
        sa.Column("max_batch_bytes", sa.BigInteger(), nullable=False),
        sa.Column("max_total_files", sa.Integer(), nullable=False),
        sa.Column("max_total_bytes", sa.BigInteger(), nullable=False),
        sa.Column(
            "committed_paths_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "staged_paths_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "completed_batches_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_upload_sessions_user_status", "upload_sessions", ["user_id", "status"])
    op.create_index("idx_upload_sessions_expires_at", "upload_sessions", ["expires_at"])


def downgrade() -> None:
    op.drop_index("idx_upload_sessions_expires_at", table_name="upload_sessions")
    op.drop_index("idx_upload_sessions_user_status", table_name="upload_sessions")
    op.drop_table("upload_sessions")

    op.drop_index("idx_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("idx_ingestion_jobs_user_status", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
