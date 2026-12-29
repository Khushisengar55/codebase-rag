"""PostgreSQL-only integration & unit tests for authentication, Alembic schema, and ownership."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import smtplib
from urllib.parse import urlsplit

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect, select, text, update

from app import config as app_config
from app.main import app
from app.schemas import CodeChunk
from app.services import auth as auth_svc
from app.services import database as db_svc
from app.services.embeddings import sanitize_error_message as emb_sanitize_error
from app.services.rag import sanitize_error_message as rag_sanitize_error
from app.services.vector_store import ChromaVectorStore


# ---------------------------------------------------------------------------
# Pure Unit Tests (no external DB server required)
# ---------------------------------------------------------------------------

def test_database_configuration_rejects_missing_or_sqlite_urls(monkeypatch: pytest.MonkeyPatch):
    bad_empty = replace(app_config.settings, database_url="")
    monkeypatch.setattr("app.config.settings", bad_empty)
    with pytest.raises(db_svc.DatabaseConfigurationError) as empty_exc:
        db_svc.resolve_database_url()
    assert "sqlite fallback is disabled" in str(empty_exc.value).lower()

    with pytest.raises(db_svc.DatabaseConfigurationError):
        db_svc.init_database()

    for forbidden in ("sqlite:///./local.db", "sqlite+pysqlite:///:memory:", "mysql://u:p@localhost/db"):
        with pytest.raises(db_svc.DatabaseConfigurationError):
            db_svc.resolve_database_url(forbidden)

    normalized = db_svc.resolve_database_url("postgres://pguser:pgpass@db.example:5432/codebase_rag?sslmode=require")
    assert normalized == "postgresql+psycopg://pguser:pgpass@db.example:5432/codebase_rag?sslmode=require"


def test_error_sanitizers_redact_postgres_credentials():
    leaked = "OperationalError: connection failed for postgresql+psycopg://appuser:SuperSecretPass!99@127.0.0.1:5432/appdb"
    for sanitizer in (emb_sanitize_error, rag_sanitize_error):
        cleaned = sanitizer(leaked)
        assert "SuperSecretPass!99" not in cleaned
        assert "[REDACTED]" in cleaned

    safe_repr = db_svc.redact_database_url("postgresql://appuser:SuperSecretPass!99@127.0.0.1:5432/appdb")
    assert "SuperSecretPass!99" not in safe_repr
    assert "127.0.0.1:5432/appdb" in safe_repr


def test_password_hashing_uses_unique_salts_and_verifies():
    raw = "S3cur3!Passphrase#2026"
    hash_a = auth_svc.hash_password(raw)
    hash_b = auth_svc.hash_password(raw)

    assert hash_a.startswith("scrypt$")
    assert hash_a != raw
    assert hash_a != hash_b
    assert auth_svc.verify_password(raw, hash_a) is True
    assert auth_svc.verify_password(raw, hash_b) is True
    assert auth_svc.verify_password("WrongPassword123", hash_a) is False
    assert auth_svc.verify_password(raw, "malformed-hash") is False


def test_local_jwt_secret_persists_in_app_data_dir_when_env_secret_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    secret_dir = tmp_path / "local_data"
    monkeypatch.setattr(
        "app.config.settings",
        replace(
            app_config.settings,
            app_data_dir=str(secret_dir),
            auth_secret_key="",
        ),
    )

    token, _ = auth_svc.create_access_token("u_local_1", "autosecret@example.com")
    secret_file = secret_dir / ".auth_secret_key"
    assert secret_file.exists()

    auth_svc._LOCAL_SECRET_CACHE.clear()
    decoded = auth_svc.decode_access_token(token)
    assert decoded["sub"] == "u_local_1"
    assert decoded["email"] == "autosecret@example.com"


# ---------------------------------------------------------------------------
# PostgreSQL + Alembic Integration Tests (isolated TEST_DATABASE_URL)
# ---------------------------------------------------------------------------

def test_postgres_alembic_schema_tables_and_idempotent_migrations(
    isolated_pg_test_db: str,
    tmp_path: Path,
):
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir(parents=True)
    sentinel = chroma_dir / "chroma_marker.txt"
    sentinel.write_text("preserve existing chromadb files", encoding="utf-8")

    # Repeated Alembic upgrade head runs cleanly and preserves existing rows
    user, _, _ = auth_svc.register_user(
        "persist@example.com",
        "StrongPass!123",
        "Persist User",
        custom_db_url=isolated_pg_test_db,
    )
    db_svc.run_alembic_migrations(isolated_pg_test_db)

    engine = db_svc.get_engine(isolated_pg_test_db)
    insp = inspect(engine)
    assert engine.dialect.name == "postgresql"

    tables = set(insp.get_table_names())
    assert {
        "users",
        "saved_projects",
        "chat_sessions",
        "chat_messages",
        "password_reset_tokens",
        "ingestion_jobs",
        "upload_sessions",
        "alembic_version",
    }.issubset(tables)

    user_columns = {col["name"] for col in insp.get_columns("users")}
    assert "token_version" in user_columns

    fetched = auth_svc.get_user_by_id(user.id, custom_db_url=isolated_pg_test_db)
    assert fetched is not None
    assert fetched.email == "persist@example.com"
    assert sentinel.read_text(encoding="utf-8") == "preserve existing chromadb files"


def test_postgres_foreign_key_cascade_between_tables(isolated_pg_test_db: str):
    user, _, _ = auth_svc.register_user(
        "cascade@example.com",
        "StrongPass!123",
        "Cascade User",
        custom_db_url=isolated_pg_test_db,
    )
    now_dt = datetime.now(timezone.utc)

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        session.add(
            db_svc.SavedProjectModel(
                id="proj1",
                user_id=user.id,
                repo_id="repo123",
                repo_url="https://github.com/org/repo.git",
                created_at=now_dt,
                updated_at=now_dt,
            )
        )
        session.add(
            db_svc.ChatSessionModel(
                id="sess1",
                user_id=user.id,
                repo_id="repo123",
                title="First Chat",
                created_at=now_dt,
                updated_at=now_dt,
            )
        )
        session.flush()
        session.add(
            db_svc.ChatMessageModel(
                id="msg1",
                session_id="sess1",
                role="user",
                content="What does main.py do?",
                created_at=now_dt,
            )
        )
        session.add(
            db_svc.PasswordResetTokenModel(
                id="prt1",
                user_id=user.id,
                token_hash="hashed_token_abc",
                expires_at=now_dt + timedelta(minutes=30),
                created_at=now_dt,
            )
        )

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        target = session.get(db_svc.UserModel, user.id)
        assert target is not None
        session.delete(target)

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        assert session.execute(text("SELECT COUNT(*) FROM saved_projects")).scalar_one() == 0
        assert session.execute(text("SELECT COUNT(*) FROM chat_sessions")).scalar_one() == 0
        assert session.execute(text("SELECT COUNT(*) FROM chat_messages")).scalar_one() == 0
        assert session.execute(text("SELECT COUNT(*) FROM password_reset_tokens")).scalar_one() == 0


def test_signup_and_duplicate_email_enforcement(isolated_pg_test_db: str):
    client = TestClient(app)

    resp = client.post(
        "/api/auth/signup",
        json={
            "email": "  Alice@Example.COM ",
            "password": "StrongPassword!123",
            "full_name": "  Alice Developer  ",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["token_type"] == "bearer"
    assert data["expires_in"] > 0
    assert data["access_token"].count(".") == 2
    assert data["user"]["email"] == "alice@example.com"
    assert data["user"]["full_name"] == "Alice Developer"
    assert "password" not in data["user"]
    assert "password_hash" not in data["user"]

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        pw_hash = session.execute(
            select(db_svc.UserModel.password_hash).where(db_svc.UserModel.email == "alice@example.com")
        ).scalar_one_or_none()
    assert pw_hash is not None
    assert pw_hash != "StrongPassword!123"
    assert str(pw_hash).startswith("scrypt$")

    dup_resp = client.post(
        "/api/auth/signup",
        json={
            "email": "ALICE@example.com",
            "password": "AnotherPassword!456",
            "full_name": "Alice Two",
        },
    )
    assert dup_resp.status_code == 409
    assert "already exists" in dup_resp.json()["detail"].lower()


def test_signup_rejects_invalid_payloads(isolated_pg_test_db: str):
    client = TestClient(app)

    bad_email = client.post(
        "/api/auth/signup",
        json={"email": "not-an-email", "password": "ValidPassword123", "full_name": "Test"},
    )
    assert bad_email.status_code == 422

    short_pw = client.post(
        "/api/auth/signup",
        json={"email": "valid@example.com", "password": "short", "full_name": "Test"},
    )
    assert short_pw.status_code == 422


def test_login_success_wrong_password_and_unknown_email(isolated_pg_test_db: str):
    client = TestClient(app)

    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "bob@example.com",
            "password": "CorrectPassword!99",
            "full_name": "Bob Smith",
        },
    )
    assert signup.status_code == 201

    login_ok = client.post(
        "/api/auth/login",
        json={"email": "BOB@example.com", "password": "CorrectPassword!99"},
    )
    assert login_ok.status_code == 200
    body = login_ok.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "bob@example.com"
    assert "password_hash" not in body["user"]

    wrong_pw = client.post(
        "/api/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword!99"},
    )
    assert wrong_pw.status_code == 401
    assert wrong_pw.json()["detail"] == "Invalid email or password."

    unknown_email = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "CorrectPassword!99"},
    )
    assert unknown_email.status_code == 401
    assert unknown_email.json()["detail"] == "Invalid email or password."


def test_auth_me_valid_missing_invalid_tampered_and_expired_tokens(isolated_pg_test_db: str):
    client = TestClient(app)

    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "carol@example.com",
            "password": "CarolPassword!123",
            "full_name": "Carol Lee",
        },
    )
    assert signup.status_code == 201
    user_data = signup.json()["user"]
    valid_token = signup.json()["access_token"]

    me_ok = client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_token}"})
    assert me_ok.status_code == 200
    assert me_ok.json()["id"] == user_data["id"]
    assert me_ok.json()["email"] == "carol@example.com"

    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer not.a.valid.jwt"}).status_code == 401

    h_b64, p_b64, s_b64 = valid_token.split(".")
    pad = "=" * (-len(p_b64) % 4)
    tampered_payload = json.loads(base64.urlsafe_b64decode(p_b64 + pad).decode("utf-8"))
    tampered_payload["sub"] = "forged-admin-id"
    forged_p_b64 = (
        base64.urlsafe_b64encode(json.dumps(tampered_payload, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    forged_token = f"{h_b64}.{forged_p_b64}.{s_b64}"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {forged_token}"}).status_code == 401

    none_header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode("ascii")
    none_token = f"{none_header}.{p_b64}.{s_b64}"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {none_token}"}).status_code == 401

    expired_token, _ = auth_svc.create_access_token(
        user_data["id"],
        user_data["email"],
        expires_delta=timedelta(seconds=-10),
    )
    me_expired = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert me_expired.status_code == 401
    assert "expired" in me_expired.json()["detail"].lower()


def test_inactive_or_deleted_user_rejected(isolated_pg_test_db: str):
    client = TestClient(app)
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "deactivated@example.com",
            "password": "StrongPassword!123",
            "full_name": "Inactive User",
        },
    )
    assert signup.status_code == 201
    user_id = signup.json()["user"]["id"]
    token = signup.json()["access_token"]

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        session.execute(
            update(db_svc.UserModel).where(db_svc.UserModel.id == user_id).values(is_active=False)
        )

    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    login_inactive = client.post(
        "/api/auth/login",
        json={"email": "deactivated@example.com", "password": "StrongPassword!123"},
    )
    assert login_inactive.status_code == 403


def test_operator_api_access_token_remains_independent_of_user_jwt(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    client = TestClient(app)
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "operator_coexist@example.com",
            "password": "StrongPassword!123",
            "full_name": "Operator Coexist",
        },
    )
    assert signup.status_code == 201
    user_jwt = signup.json()["access_token"]

    monkeypatch.setattr(
        "app.security.settings",
        replace(app_config.settings, api_access_token="operator_secret_key", rate_limit_enabled=False),
    )

    blocked = client.get("/api/auth/me", headers={"Authorization": f"Bearer {user_jwt}"})
    assert blocked.status_code == 401

    allowed = client.get(
        "/api/auth/me",
        headers={
            "X-API-Key": "operator_secret_key",
            "Authorization": f"Bearer {user_jwt}",
        },
    )
    assert allowed.status_code == 200
    assert allowed.json()["email"] == "operator_coexist@example.com"


def test_forgot_and_reset_password_end_to_end_with_mocked_smtp(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    sent_messages: list = []

    class _FakeSMTP:
        def __init__(self, host, port, timeout=10):
            self.host = host
            self.port = port
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starttls(self, context=None):
            return None

        def login(self, user, password):
            return None

        def send_message(self, msg):
            sent_messages.append(msg)

    smtp_settings = replace(
        app_config.settings,
        smtp_host="smtp.example.local",
        smtp_port=587,
        smtp_username="mailer@example.local",
        smtp_password="smtp_secret_password",
        smtp_from_email="no-reply@example.local",
        smtp_use_tls=True,
        smtp_use_ssl=False,
        frontend_base_url="http://localhost:5174",
    )
    monkeypatch.setattr("app.config.settings", smtp_settings)
    monkeypatch.setattr("app.security.settings", smtp_settings)
    monkeypatch.setattr("app.services.auth.smtplib.SMTP", _FakeSMTP)

    client = TestClient(app)

    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "resetuser@example.com",
            "password": "OldPassword!123",
            "full_name": "Reset User",
        },
    )
    assert signup.status_code == 201
    user_id = signup.json()["user"]["id"]

    unknown_resp = client.post(
        "/api/auth/forgot-password",
        json={"email": "nonexistent@example.com"},
    )
    assert unknown_resp.status_code == 200
    assert "token" not in unknown_resp.json()
    assert len(sent_messages) == 0

    known_resp = client.post(
        "/api/auth/forgot-password",
        json={"email": "ResetUser@Example.com"},
    )
    assert known_resp.status_code == 200
    assert known_resp.json() == unknown_resp.json()
    assert len(sent_messages) == 1

    email_body = sent_messages[0].get_content()
    match = re.search(r"Reset Token:\s*([^\s]+)", email_body)
    assert match is not None
    raw_token = match.group(1)
    assert f"mode=reset-password&token={raw_token}" in email_body

    expected_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        rows = session.execute(
            select(db_svc.PasswordResetTokenModel).where(
                db_svc.PasswordResetTokenModel.user_id == user_id
            )
        ).scalars().all()
    assert len(rows) == 1
    assert rows[0].token_hash == expected_hash
    assert rows[0].token_hash != raw_token
    assert rows[0].used_at is None

    reset_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_token, "new_password": "NewStrongPassword!456"},
    )
    assert reset_resp.status_code == 200
    assert "reset successfully" in reset_resp.json()["message"].lower()

    assert client.post(
        "/api/auth/login",
        json={"email": "resetuser@example.com", "password": "OldPassword!123"},
    ).status_code == 401

    new_login = client.post(
        "/api/auth/login",
        json={"email": "resetuser@example.com", "password": "NewStrongPassword!456"},
    )
    assert new_login.status_code == 200
    new_jwt = new_login.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_jwt}"}).status_code == 200

    reuse_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_token, "new_password": "AnotherPassword!789"},
    )
    assert reuse_resp.status_code == 400
    assert "invalid or expired" in reuse_resp.json()["detail"].lower()


def test_reset_password_rejects_expired_invalid_and_superseded_tokens(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    sent_tokens: list[str] = []

    def _capture_email(*, to_email, full_name, raw_token, expires_minutes):
        sent_tokens.append(raw_token)
        return True

    monkeypatch.setattr("app.services.auth.send_password_reset_email", _capture_email)

    client = TestClient(app)
    assert client.post(
        "/api/auth/signup",
        json={
            "email": "expiry@example.com",
            "password": "InitialPassword!123",
            "full_name": "Expiry User",
        },
    ).status_code == 201

    auth_svc.request_password_reset(
        "expiry@example.com",
        custom_db_url=isolated_pg_test_db,
        expires_delta=timedelta(seconds=-5),
    )
    expired_token = sent_tokens.pop()
    exp_resp = client.post(
        "/api/auth/reset-password",
        json={"token": expired_token, "new_password": "UpdatedPassword!456"},
    )
    assert exp_resp.status_code == 400
    assert "invalid or expired" in exp_resp.json()["detail"].lower()

    assert client.post("/api/auth/forgot-password", json={"email": "expiry@example.com"}).status_code == 200
    first_token = sent_tokens.pop()
    assert client.post("/api/auth/forgot-password", json={"email": "expiry@example.com"}).status_code == 200
    second_token = sent_tokens.pop()
    assert first_token != second_token

    assert client.post(
        "/api/auth/reset-password",
        json={"token": first_token, "new_password": "UpdatedPassword!456"},
    ).status_code == 400

    assert client.post(
        "/api/auth/reset-password",
        json={"token": "completely-forged-token-value", "new_password": "UpdatedPassword!456"},
    ).status_code == 400

    assert client.post(
        "/api/auth/reset-password",
        json={"token": second_token, "new_password": "UpdatedPassword!456"},
    ).status_code == 200


def test_forgot_password_handles_missing_or_failing_smtp_without_leaking_tokens(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    client = TestClient(app)
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "smtpguard@example.com",
            "password": "StrongPassword!123",
            "full_name": "SMTP Guard",
        },
    )
    assert signup.status_code == 201
    user_id = signup.json()["user"]["id"]

    no_smtp = replace(app_config.settings, smtp_host="")
    monkeypatch.setattr("app.config.settings", no_smtp)
    monkeypatch.setattr("app.security.settings", no_smtp)
    resp_unconfigured = client.post("/api/auth/forgot-password", json={"email": "smtpguard@example.com"})
    assert resp_unconfigured.status_code == 200
    assert "token" not in resp_unconfigured.json()

    class _FailingSMTP:
        def __init__(self, *args, **kwargs):
            raise smtplib.SMTPConnectError(421, "SMTP service unavailable")

    fail_smtp = replace(no_smtp, smtp_host="smtp.broken.local", smtp_port=587)
    monkeypatch.setattr("app.config.settings", fail_smtp)
    monkeypatch.setattr("app.security.settings", fail_smtp)
    monkeypatch.setattr("app.services.auth.smtplib.SMTP", _FailingSMTP)

    resp_fail = client.post("/api/auth/forgot-password", json={"email": "smtpguard@example.com"})
    assert resp_fail.status_code == 200
    assert "token" not in resp_fail.json()

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        active_tokens = session.execute(
            select(db_svc.PasswordResetTokenModel).where(
                db_svc.PasswordResetTokenModel.user_id == user_id,
                db_svc.PasswordResetTokenModel.used_at.is_(None),
            )
        ).scalars().all()
    assert len(active_tokens) == 0


def test_repository_ownership_isolation_uniform_404_and_duplicate_rejection(
    isolated_pg_test_db: str,
):
    alice, _, _ = auth_svc.register_user(
        "alice_owner@example.com", "StrongPass!123", "Alice Owner", custom_db_url=isolated_pg_test_db
    )
    bob, _, _ = auth_svc.register_user(
        "bob_other@example.com", "StrongPass!123", "Bob Other", custom_db_url=isolated_pg_test_db
    )

    created = auth_svc.register_project_owner(
        repo_id="repo_owned_01",
        user_id=alice.id,
        repo_url="https://github.com/pallets/flask.git",
        source_mode="github",
        language_counts={"Python": 12},
        indexing_status="queued",
        custom_db_url=isolated_pg_test_db,
    )
    assert created["user_id"] == alice.id
    assert created["repo_id"] == "repo_owned_01"
    assert created["display_name"] == "pallets/flask"
    assert auth_svc.get_repo_owner("repo_owned_01", custom_db_url=isolated_pg_test_db) == alice.id
    assert auth_svc.get_user_repo_ids(alice.id, custom_db_url=isolated_pg_test_db) == {"repo_owned_01"}
    assert auth_svc.get_user_repo_ids(bob.id, custom_db_url=isolated_pg_test_db) == set()

    assert auth_svc.require_repo_access("repo_owned_01", alice.id, custom_db_url=isolated_pg_test_db) == alice.id

    with pytest.raises(HTTPException) as bob_exc:
        auth_svc.require_repo_access("repo_owned_01", bob.id, custom_db_url=isolated_pg_test_db)
    with pytest.raises(HTTPException) as missing_exc:
        auth_svc.require_repo_access("nonexistent_repo_99", alice.id, custom_db_url=isolated_pg_test_db)
    with pytest.raises(HTTPException) as anon_exc:
        auth_svc.require_repo_access("repo_owned_01", None, custom_db_url=isolated_pg_test_db)

    assert bob_exc.value.status_code == 404
    assert missing_exc.value.status_code == 404
    assert anon_exc.value.status_code == 404
    assert bob_exc.value.detail.replace("repo_owned_01", "X") == missing_exc.value.detail.replace("nonexistent_repo_99", "X")

    with pytest.raises(auth_svc.DuplicateRepositoryOwnershipError):
        auth_svc.register_project_owner(
            repo_id="repo_owned_01",
            user_id=bob.id,
            custom_db_url=isolated_pg_test_db,
        )
    with pytest.raises(auth_svc.DuplicateRepositoryOwnershipError):
        auth_svc.register_project_owner(
            repo_id="repo_owned_01",
            user_id=alice.id,
            custom_db_url=isolated_pg_test_db,
        )

    assert auth_svc.update_project_index_status(
        "repo_owned_01",
        user_id=bob.id,
        indexing_status="failed",
        custom_db_url=isolated_pg_test_db,
    ) is False
    assert auth_svc.update_project_index_status(
        "repo_owned_01",
        user_id=alice.id,
        indexing_status="completed",
        files_processed=12,
        total_chunks=40,
        indexed_chunks=40,
        custom_db_url=isolated_pg_test_db,
    ) is True
    assert auth_svc.update_project_index_status(
        "untracked_service_repo",
        user_id=None,
        indexing_status="completed",
        custom_db_url=isolated_pg_test_db,
    ) is False


def test_legacy_repository_claim_verifies_chroma_and_blocks_hijacking(
    isolated_pg_test_db: str,
    tmp_path: Path,
):
    alice, _, _ = auth_svc.register_user(
        "alice_claim@example.com", "StrongPass!123", "Alice Claim", custom_db_url=isolated_pg_test_db
    )
    bob, _, _ = auth_svc.register_user(
        "bob_hijack@example.com", "StrongPass!123", "Bob Hijack", custom_db_url=isolated_pg_test_db
    )

    tmp_vstore = ChromaVectorStore(
        persist_dir=tmp_path / "chroma_isolated",
        collection_name="test_legacy_claim",
    )
    tmp_vstore.upsert_chunks(
        [
            CodeChunk(
                chunk_id="legacy_c1",
                repo_id="legacy_flask_01",
                file_path="app.py",
                language="Python",
                symbol_name="create_app",
                symbol_type="function",
                start_line=1,
                end_line=10,
                content="def create_app():\n    return 'flask'\n",
            ),
            CodeChunk(
                chunk_id="legacy_c2",
                repo_id="legacy_flask_01",
                file_path="README.md",
                language="Markdown",
                symbol_name=None,
                symbol_type="block",
                start_line=1,
                end_line=4,
                content="# Legacy Demo\n",
            ),
        ],
        [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]],
    )

    with pytest.raises(HTTPException) as pre_claim_exc:
        auth_svc.require_repo_access("legacy_flask_01", alice.id, custom_db_url=isolated_pg_test_db)
    assert pre_claim_exc.value.status_code == 404

    with pytest.raises(auth_svc.LegacyRepositoryNotFoundError):
        auth_svc.claim_legacy_repository(
            "does_not_exist_in_chroma",
            alice.id,
            vector_store=tmp_vstore,
            custom_db_url=isolated_pg_test_db,
        )

    claimed = auth_svc.claim_legacy_repository(
        "legacy_flask_01",
        alice.id,
        display_name="Flask Legacy",
        vector_store=tmp_vstore,
        custom_db_url=isolated_pg_test_db,
    )
    assert claimed["user_id"] == alice.id
    assert claimed["files_processed"] == 2
    assert claimed["indexed_chunks"] == 2
    assert claimed["language_counts"] == {"Python": 1, "Markdown": 1}
    assert tmp_vstore.count("legacy_flask_01") == 2

    assert auth_svc.require_repo_access("legacy_flask_01", alice.id, custom_db_url=isolated_pg_test_db) == alice.id
    with pytest.raises(HTTPException) as bob_exc:
        auth_svc.require_repo_access("legacy_flask_01", bob.id, custom_db_url=isolated_pg_test_db)
    assert bob_exc.value.status_code == 404

    with pytest.raises(auth_svc.DuplicateRepositoryOwnershipError):
        auth_svc.claim_legacy_repository(
            "legacy_flask_01",
            alice.id,
            vector_store=tmp_vstore,
            custom_db_url=isolated_pg_test_db,
        )
    with pytest.raises(auth_svc.DuplicateRepositoryOwnershipError):
        auth_svc.claim_legacy_repository(
            "legacy_flask_01",
            bob.id,
            vector_store=tmp_vstore,
            custom_db_url=isolated_pg_test_db,
        )


def _mint_custom_jwt(payload: dict, secret: str) -> str:
    """Create a properly signed HS256 JWT with arbitrary payload claims for security tests."""
    import hmac as _hmac

    header_b64 = auth_svc._b64url_encode(b'{"alg":"HS256","typ":"JWT"}')
    payload_b64 = auth_svc._b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = _hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{auth_svc._b64url_encode(sig)}"


def test_password_reset_revokes_existing_multi_device_jwts_and_preserves_other_users(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    sent_tokens: list[str] = []

    def _capture_email(*, to_email, full_name, raw_token, expires_minutes):
        sent_tokens.append(raw_token)
        return True

    monkeypatch.setattr("app.services.auth.send_password_reset_email", _capture_email)

    client = TestClient(app)

    # Register Target User (User A) and Unrelated User (User B)
    signup_a = client.post(
        "/api/auth/signup",
        json={
            "email": "multidevice@example.com",
            "password": "InitialPassword!123",
            "full_name": "Multi Device User",
        },
    )
    assert signup_a.status_code == 201
    user_a_id = signup_a.json()["user"]["id"]

    signup_b = client.post(
        "/api/auth/signup",
        json={
            "email": "otheruser@example.com",
            "password": "OtherPassword!123",
            "full_name": "Other User",
        },
    )
    assert signup_b.status_code == 201
    user_b_id = signup_b.json()["user"]["id"]
    user_b_token = signup_b.json()["access_token"]

    # Register an owned repository for User A to verify workspace routes also enforce revocation
    auth_svc.register_project_owner(
        repo_id="repo_revoke_check",
        user_id=user_a_id,
        repo_url="https://github.com/org/revoke-check.git",
        indexing_status="completed",
        custom_db_url=isolated_pg_test_db,
    )

    # Login on Device A and Device B
    login_a = client.post(
        "/api/auth/login",
        json={"email": "multidevice@example.com", "password": "InitialPassword!123"},
    )
    login_b = client.post(
        "/api/auth/login",
        json={"email": "multidevice@example.com", "password": "InitialPassword!123"},
    )
    assert login_a.status_code == 200
    assert login_b.status_code == 200
    device_a_token = login_a.json()["access_token"]
    device_b_token = login_b.json()["access_token"]
    assert device_a_token != device_b_token

    assert auth_svc.decode_access_token(device_a_token)["token_version"] == 1
    assert auth_svc.decode_access_token(device_b_token)["token_version"] == 1

    # Both devices and User B can call authenticated endpoints before reset
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {device_a_token}"}).status_code == 200
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {device_b_token}"}).status_code == 200
    assert client.get("/api/projects", headers={"Authorization": f"Bearer {device_a_token}"}).status_code == 200
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {user_b_token}"}).status_code == 200

    # Request and perform password reset for User A
    assert client.post(
        "/api/auth/forgot-password",
        json={"email": "multidevice@example.com"},
    ).status_code == 200
    raw_reset_token = sent_tokens.pop()

    reset_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_reset_token, "new_password": "ResetPassword!456"},
    )
    assert reset_resp.status_code == 200

    # User A's token_version incremented atomically in PostgreSQL; User B's stayed at 1
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        ver_a = session.execute(
            select(db_svc.UserModel.token_version).where(db_svc.UserModel.id == user_a_id)
        ).scalar_one()
        ver_b = session.execute(
            select(db_svc.UserModel.token_version).where(db_svc.UserModel.id == user_b_id)
        ).scalar_one()
        alembic_rev = session.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    assert ver_a == 2
    assert ver_b == 1
    assert alembic_rev == "20261228_0003"

    # Both old tokens (Device A and Device B) and signup token are immediately rejected
    for stale_token in (signup_a.json()["access_token"], device_a_token, device_b_token):
        me_stale = client.get("/api/auth/me", headers={"Authorization": f"Bearer {stale_token}"})
        assert me_stale.status_code == 401
        assert "revoked" in me_stale.json()["detail"].lower()

        proj_stale = client.get("/api/projects", headers={"Authorization": f"Bearer {stale_token}"})
        assert proj_stale.status_code == 401

        owned_stale = client.get(
            "/api/projects/repo_revoke_check",
            headers={"Authorization": f"Bearer {stale_token}"},
        )
        assert owned_stale.status_code == 401

    # Unrelated User B's token remains completely valid
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {user_b_token}"}).status_code == 200

    # Old password fails, new password succeeds and issues version 2 JWT
    assert client.post(
        "/api/auth/login",
        json={"email": "multidevice@example.com", "password": "InitialPassword!123"},
    ).status_code == 401

    fresh_login = client.post(
        "/api/auth/login",
        json={"email": "multidevice@example.com", "password": "ResetPassword!456"},
    )
    assert fresh_login.status_code == 200
    fresh_token = fresh_login.json()["access_token"]
    assert auth_svc.decode_access_token(fresh_token)["token_version"] == 2
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {fresh_token}"}).status_code == 200
    assert (
        client.get(
            "/api/projects/repo_revoke_check",
            headers={"Authorization": f"Bearer {fresh_token}"},
        ).status_code
        == 200
    )

    # A second password reset increments token_version to 3 and revokes the v2 JWT
    assert client.post(
        "/api/auth/forgot-password",
        json={"email": "multidevice@example.com"},
    ).status_code == 200
    second_reset_token = sent_tokens.pop()
    assert (
        client.post(
            "/api/auth/reset-password",
            json={"token": second_reset_token, "new_password": "ThirdPassword!789"},
        ).status_code
        == 200
    )
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {fresh_token}"}).status_code == 401

    with db_svc.get_db_session(isolated_pg_test_db) as session:
        ver_a_after = session.execute(
            select(db_svc.UserModel.token_version).where(db_svc.UserModel.id == user_a_id)
        ).scalar_one()
    assert ver_a_after == 3


def test_legacy_missing_invalid_and_forged_token_version_claims_rejected(isolated_pg_test_db: str):
    client = TestClient(app)
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "legacyclaim@example.com",
            "password": "StrongPassword!123",
            "full_name": "Claim Tester",
        },
    )
    assert signup.status_code == 201
    user_id = signup.json()["user"]["id"]
    email = signup.json()["user"]["email"]

    secret = auth_svc.get_jwt_secret()
    future_exp = int(datetime.now(timezone.utc).timestamp()) + 3600
    past_exp = int(datetime.now(timezone.utc).timestamp()) - 30

    # 1. Properly signed non-expired JWT WITHOUT token_version (legacy token) must be rejected
    legacy_payload = {
        "sub": user_id,
        "email": email,
        "type": "access",
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "exp": future_exp,
        "jti": "legacy123",
    }
    legacy_token = _mint_custom_jwt(legacy_payload, secret)
    with pytest.raises(auth_svc.InvalidTokenError, match="token version"):
        auth_svc.decode_access_token(legacy_token, secret_key=secret)
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {legacy_token}"}).status_code == 401

    # 2. Invalid / non-positive / boolean / string token_version claims must be rejected
    for bad_ver in (0, -1, "1", True, None):
        bad_payload = dict(legacy_payload, token_version=bad_ver)
        bad_token = _mint_custom_jwt(bad_payload, secret)
        with pytest.raises(auth_svc.InvalidTokenError):
            auth_svc.decode_access_token(bad_token, secret_key=secret)
        assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_token}"}).status_code == 401

    # 3. Signed token claiming a higher future version (99) than stored DB version (1) must be rejected
    future_ver_token = _mint_custom_jwt(dict(legacy_payload, token_version=99), secret)
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {future_ver_token}"}).status_code == 401

    # 4. Expired token with matching version must remain rejected
    expired_v1 = _mint_custom_jwt(dict(legacy_payload, exp=past_exp, token_version=1), secret)
    resp_exp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_v1}"})
    assert resp_exp.status_code == 401
    assert "expired" in resp_exp.json()["detail"].lower()


def test_concurrent_reset_password_consumes_token_once_and_increments_atomically(
    isolated_pg_test_db: str,
    monkeypatch: pytest.MonkeyPatch,
):
    from concurrent.futures import ThreadPoolExecutor

    sent_tokens: list[str] = []

    def _capture_email(*, to_email, full_name, raw_token, expires_minutes):
        sent_tokens.append(raw_token)
        return True

    monkeypatch.setattr("app.services.auth.send_password_reset_email", _capture_email)

    user, _, _ = auth_svc.register_user(
        "atomicreset@example.com",
        "InitialPass!123",
        "Atomic Reset",
        custom_db_url=isolated_pg_test_db,
    )
    auth_svc.request_password_reset(
        "atomicreset@example.com",
        custom_db_url=isolated_pg_test_db,
    )
    raw_token = sent_tokens.pop()

    def _attempt(new_pw: str) -> str:
        try:
            auth_svc.reset_password_with_token(
                raw_token,
                new_pw,
                custom_db_url=isolated_pg_test_db,
            )
            return "ok"
        except auth_svc.InvalidResetTokenError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_attempt, ["ConcurrentA!123", "ConcurrentB!123"]))

    assert sorted(results) == ["ok", "rejected"]
    with db_svc.get_db_session(isolated_pg_test_db) as session:
        final_ver = session.execute(
            select(db_svc.UserModel.token_version).where(db_svc.UserModel.id == user.id)
        ).scalar_one()
    assert final_ver == 2

