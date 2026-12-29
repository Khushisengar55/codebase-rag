"""Initial PostgreSQL schema for users, saved projects, chat history, and password resets.

Revision ID: 20261228_0001
Revises:
Create Date: 2026-12-28 00:00:00+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261228_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("bio", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("uq_users_email_lower", "users", [sa.text("LOWER(email)")], unique=True)

    op.create_table(
        "saved_projects",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("repo_id", sa.String(length=128), nullable=False, unique=True),
        sa.Column("repo_url", sa.Text(), nullable=False),
        sa.Column("source_mode", sa.String(length=32), nullable=False, server_default=sa.text("'github'")),
        sa.Column("display_name", sa.String(length=255), nullable=False, server_default=sa.text("''")),
        sa.Column("total_files_discovered", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("supported_files", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("ignored_files", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("files_processed", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("total_chunks", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("indexed_chunks", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "language_counts_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("indexing_status", sa.String(length=32), nullable=False, server_default=sa.text("'pending'")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "idx_saved_projects_user_updated",
        "saved_projects",
        ["user_id", sa.text("updated_at DESC")],
    )

    op.create_table(
        "chat_sessions",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("repo_id", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False, server_default=sa.text("'New Conversation'")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "idx_chat_sessions_user_repo_updated",
        "chat_sessions",
        ["user_id", "repo_id", sa.text("updated_at DESC")],
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "citations_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("search_mode", sa.String(length=32), nullable=True),
        sa.Column("retrieved_chunks_count", sa.Integer(), nullable=True),
        sa.Column("distinct_files_count", sa.Integer(), nullable=True),
        sa.Column("evidence_scope", sa.String(length=32), nullable=True),
        sa.Column("query_intent", sa.String(length=64), nullable=True),
        sa.Column("retrieval_passes", sa.Integer(), nullable=True),
        sa.Column("is_error", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_chat_messages_role"),
    )
    op.create_index(
        "idx_chat_messages_session_created",
        "chat_messages",
        ["session_id", sa.text("created_at ASC")],
    )

    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("token_hash", sa.String(length=128), nullable=False, unique=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_password_reset_tokens_user_id", "password_reset_tokens", ["user_id"])


def downgrade() -> None:
    op.drop_index("idx_password_reset_tokens_user_id", table_name="password_reset_tokens")
    op.drop_table("password_reset_tokens")

    op.drop_index("idx_chat_messages_session_created", table_name="chat_messages")
    op.drop_table("chat_messages")

    op.drop_index("idx_chat_sessions_user_repo_updated", table_name="chat_sessions")
    op.drop_table("chat_sessions")

    op.drop_index("idx_saved_projects_user_updated", table_name="saved_projects")
    op.drop_table("saved_projects")

    op.drop_index("uq_users_email_lower", table_name="users")
    op.drop_table("users")
