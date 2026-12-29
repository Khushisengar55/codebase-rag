"""Shared PostgreSQL-only test fixtures, safety guards, and authenticated user helpers."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit
import uuid

import pytest
from sqlalchemy import text

from app import config as app_config
from app.schemas import UserResponse
from app.services import auth as auth_svc
from app.services import database as db_svc
from app.services import ingestor as ing_mod
from app.services import upload_sessions as up_mod

_MIGRATED_TEST_URLS: set[str] = set()


def resolve_isolated_postgres_test_url() -> str:
    """Require an explicit PostgreSQL TEST_DATABASE_URL pointing to a dedicated test database."""
    raw = (os.getenv("TEST_DATABASE_URL") or app_config.settings.test_database_url or "").strip()
    if not raw:
        pytest.fail(
            "TEST_DATABASE_URL is required for PostgreSQL integration tests "
            "(for example: postgresql://postgres:<password>@127.0.0.1:5432/codebase_rag_test). "
            "SQLite fallback is disabled."
        )

    normalized = db_svc.resolve_database_url(raw, env_name="TEST_DATABASE_URL")
    parsed = urlsplit(normalized)
    db_name = (parsed.path or "").lstrip("/").lower()
    if "test" not in db_name:
        pytest.fail(
            f"Safety check refused to run destructive test truncation on database '{db_name}'. "
            "TEST_DATABASE_URL must target an isolated test database containing 'test' in its name."
        )

    prod_raw = (app_config.settings.database_url or "").strip()
    if prod_raw:
        try:
            prod_norm = db_svc.resolve_database_url(prod_raw, env_name="DATABASE_URL")
            prod_db_name = (urlsplit(prod_norm).path or "").lstrip("/").lower()
            if prod_norm == normalized and "test" not in prod_db_name:
                pytest.fail("TEST_DATABASE_URL must not match a non-test DATABASE_URL.")
        except db_svc.DatabaseConfigurationError:
            pass

    return normalized


def truncate_pg_tables(test_db_url: str) -> None:
    """Clean all application tables between isolated PostgreSQL tests without dropping migrations."""
    engine = db_svc.get_engine(test_db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE chat_messages, chat_sessions, password_reset_tokens, "
                "upload_sessions, ingestion_jobs, saved_projects, users "
                "RESTART IDENTITY CASCADE;"
            )
        )


def _reset_volatile_runtime_state() -> None:
    """Clear in-memory upload session and ingestion job tracking between isolated tests."""
    with ing_mod._jobs_lock:
        ing_mod._ingestion_jobs.clear()
        ing_mod._job_owners.clear()
        ing_mod._job_db_urls.clear()
        ing_mod._active_urls.clear()
        ing_mod._cancelled_jobs.clear()
        ing_mod._ingestion_store.clear()
    up_mod.clear_all_upload_sessions()


@pytest.fixture(scope="session", autouse=True)
def _guard_against_non_test_postgres_engines():
    """Block any accidental PostgreSQL engine creation targeting a non-test database during pytest."""
    orig_get_engine = db_svc.get_engine

    def _safe_get_engine(custom_db_url: str | None = None):
        resolved = db_svc.resolve_database_url(custom_db_url)
        db_name = (urlsplit(resolved).path or "").lstrip("/").lower()
        if "test" not in db_name:
            pytest.fail(
                f"Safety guard refused PostgreSQL engine connection to non-test database '{db_name}' during pytest."
            )
        return orig_get_engine(custom_db_url)

    mp = pytest.MonkeyPatch()
    mp.setattr(db_svc, "get_engine", _safe_get_engine)
    mp.setattr(auth_svc, "get_engine", _safe_get_engine, raising=False)
    try:
        yield
    finally:
        mp.undo()


@pytest.fixture
def isolated_pg_test_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Bind app configuration to an isolated PostgreSQL test DB and apply Alembic migrations."""
    test_db_url = resolve_isolated_postgres_test_url()
    app_data_dir = tmp_path / "persistent_data"

    test_settings = replace(
        app_config.settings,
        app_data_dir=str(app_data_dir),
        database_url=test_db_url,
        test_database_url=test_db_url,
        auth_secret_key="unit-test-jwt-secret-key-at-least-32-bytes-long",
        auth_access_token_expire_minutes=60,
        rate_limit_enabled=False,
        api_access_token="",
    )
    monkeypatch.setattr("app.config.settings", test_settings)
    monkeypatch.setattr("app.security.settings", test_settings)

    needs_migrations = test_db_url not in _MIGRATED_TEST_URLS
    db_svc.init_database(test_db_url, run_migrations=needs_migrations)
    _MIGRATED_TEST_URLS.add(test_db_url)

    _reset_volatile_runtime_state()
    truncate_pg_tables(test_db_url)
    try:
        yield test_db_url
    finally:
        _reset_volatile_runtime_state()
        truncate_pg_tables(test_db_url)
        db_svc.dispose_engines()


@pytest.fixture
def create_test_user(
    isolated_pg_test_db: str,
) -> Callable[..., tuple[UserResponse, str, dict[str, str]]]:
    """Factory creating real PostgreSQL user accounts with valid JWT Bearer headers."""

    def _factory(
        email: str | None = None,
        password: str = "StrongPass!123",
        full_name: str = "Test Developer",
        *,
        owned_repos: list[str] | None = None,
    ) -> tuple[UserResponse, str, dict[str, str]]:
        target_email = email or f"user_{uuid.uuid4().hex[:10]}@example.com"
        user, token, _ = auth_svc.register_user(
            target_email,
            password,
            full_name,
            custom_db_url=isolated_pg_test_db,
        )
        for rid in owned_repos or []:
            auth_svc.register_project_owner(
                repo_id=rid,
                user_id=user.id,
                repo_url=f"https://github.com/test/{rid}.git",
                indexing_status="completed",
                custom_db_url=isolated_pg_test_db,
            )
        return user, token, {"Authorization": f"Bearer {token}"}

    return _factory


@pytest.fixture
def auth_user(
    create_test_user: Callable[..., tuple[UserResponse, str, dict[str, str]]],
) -> tuple[UserResponse, str, dict[str, str]]:
    """Provide a default authenticated test user, raw JWT, and Authorization headers."""
    return create_test_user(email="primary_tester@example.com", full_name="Primary Tester")
