"""Add user token_version column for JWT session revocation on password reset.

Revision ID: 20261228_0002
Revises: 20261228_0001
Create Date: 2026-12-28 16:00:00+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261228_0002"
down_revision: Union[str, Sequence[str], None] = "20261228_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "token_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
    )


def downgrade() -> None:
    op.drop_column("users", "token_version")
