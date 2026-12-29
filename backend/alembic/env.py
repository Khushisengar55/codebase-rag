"""Alembic migration environment for PostgreSQL."""

from __future__ import annotations

from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import engine_from_config, pool

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.database import Base, resolve_database_url  # noqa: E402

config = context.config

if config.config_file_name is not None and not config.attributes.get("skip_log_config"):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_alembic_url() -> str:
    override_url = config.attributes.get("database_url")
    if override_url:
        return resolve_database_url(str(override_url))
    x_args = context.get_x_argument(as_dictionary=True)
    if "database_url" in x_args:
        return resolve_database_url(str(x_args["database_url"]))
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured:
        return resolve_database_url(configured)
    return resolve_database_url()


def run_migrations_offline() -> None:
    """Run migrations in 'offline' SQL script generation mode."""
    url = _resolve_alembic_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' PostgreSQL execution mode."""
    url = _resolve_alembic_url()
    section = dict(config.get_section(config.config_ini_section, {}) or {})
    section["sqlalchemy.url"] = url

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        future=True,
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
