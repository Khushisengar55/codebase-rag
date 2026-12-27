"""Unit and API tests for SQLite persistence and user authentication."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import smtplib
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app import config as app_config
from app.main import app
from app.services import auth as auth_svc
from app.services import database as db_svc


@pytest.fixture
def isolated_auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure an isolated SQLite DB path and JWT secret under tmp_path per test."""
    db_file = tmp_path / "persistent_data" / "codebase_rag.sqlite3"
    test_settings = replace(
        app_config.settings,
        app_data_dir=str(tmp_path / "persistent_data"),
        sqlite_db_path=str(db_file),
        auth_secret_key="unit-test-jwt-secret-key-at-least-32-bytes-long",
        auth_access_token_expire_minutes=60,
        rate_limit_enabled=False,
        api_access_token="",
    )
    monkeypatch.setattr("app.config.settings", test_settings)
    monkeypatch.setattr("app.security.settings", test_settings)
    db_svc.init_database(db_file, force=True)
    return db_file


def test_sqlite_schema_tables_created_separate_from_chroma_and_non_destructive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = tmp_path / "app_data"
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir(parents=True)
    sentinel = chroma_dir / "chroma_marker.txt"
    sentinel.write_text("preserve existing chromadb files", encoding="utf-8")

    monkeypatch.setattr(
        "app.config.settings",
        replace(
            app_config.settings,
            app_data_dir=str(data_dir),
            sqlite_db_path="",
            chroma_persist_dir=str(chroma_dir),
        ),
    )

    db_path = db_svc.init_database(force=True)
    assert db_path == data_dir / "codebase_rag.sqlite3"
    assert db_path.exists()
    assert db_path.parent != chroma_dir
    assert sentinel.read_text(encoding="utf-8") == "preserve existing chromadb files"

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    expected_tables = {
        "users",
        "saved_projects",
        "chat_sessions",
        "chat_messages",
        "password_reset_tokens",
    }
    assert expected_tables.issubset(tables)

    # Register a user, then re-run init_database(force=True) and ensure rows persist
    user, _, _ = auth_svc.register_user("persist@example.com", "StrongPass!123", "Persist User")
    db_svc.init_database(force=True)

    fetched = auth_svc.get_user_by_id(user.id)
    assert fetched is not None
    assert fetched.email == "persist@example.com"


def test_sqlite_foreign_key_cascade_between_tables(isolated_auth_env: Path):
    user, _, _ = auth_svc.register_user("cascade@example.com", "StrongPass!123", "Cascade User")
    now_iso = datetime.now(timezone.utc).isoformat()

    with db_svc.get_db_connection(isolated_auth_env) as conn:
        conn.execute(
            """
            INSERT INTO saved_projects (id, user_id, repo_id, repo_url, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("proj1", user.id, "repo123", "https://github.com/org/repo.git", now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO chat_sessions (id, user_id, repo_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("sess1", user.id, "repo123", "First Chat", now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO chat_messages (id, session_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("msg1", "sess1", "user", "What does main.py do?", now_iso),
        )
        conn.execute(
            """
            INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("prt1", user.id, "hashed_token_abc", now_iso, now_iso),
        )

        # Deleting the user should cascade through all child tables
        conn.execute("DELETE FROM users WHERE id = ?", (user.id,))

    with db_svc.get_db_connection(isolated_auth_env) as conn:
        assert conn.execute("SELECT COUNT(*) FROM saved_projects").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0] == 0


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


def test_signup_and_duplicate_email_enforcement(isolated_auth_env: Path):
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

    # Password must never be stored in plaintext in SQLite
    with db_svc.get_db_connection(isolated_auth_env) as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE email = ?",
            ("alice@example.com",),
        ).fetchone()
    assert row is not None
    assert row["password_hash"] != "StrongPassword!123"
    assert str(row["password_hash"]).startswith("scrypt$")

    # Duplicate email (exact or case-insensitive) must return 409 Conflict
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


def test_signup_rejects_invalid_payloads(isolated_auth_env: Path):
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


def test_login_success_wrong_password_and_unknown_email(isolated_auth_env: Path):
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


def test_auth_me_valid_missing_invalid_tampered_and_expired_tokens(isolated_auth_env: Path):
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

    # 1. Valid JWT succeeds
    me_ok = client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_token}"})
    assert me_ok.status_code == 200
    assert me_ok.json()["id"] == user_data["id"]
    assert me_ok.json()["email"] == "carol@example.com"

    # 2. Missing Authorization header returns 401
    me_missing = client.get("/api/auth/me")
    assert me_missing.status_code == 401

    # 3. Malformed token returns 401
    me_bad = client.get("/api/auth/me", headers={"Authorization": "Bearer not.a.valid.jwt"})
    assert me_bad.status_code == 401

    # 4. Tampered JWT payload rejected with 401
    h_b64, p_b64, s_b64 = valid_token.split(".")
    pad = "=" * (-len(p_b64) % 4)
    tampered_payload = json.loads(base64.urlsafe_b64decode(p_b64 + pad).decode("utf-8"))
    tampered_payload["sub"] = "forged-admin-id"
    forged_p_b64 = base64.urlsafe_b64encode(
        json.dumps(tampered_payload, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    forged_token = f"{h_b64}.{forged_p_b64}.{s_b64}"
    me_forged = client.get("/api/auth/me", headers={"Authorization": f"Bearer {forged_token}"})
    assert me_forged.status_code == 401

    # 5. alg=none token rejected
    none_header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode("ascii")
    none_token = f"{none_header}.{p_b64}.{s_b64}"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {none_token}"}).status_code == 401

    # 6. Expired token rejected with explicit expiry error
    expired_token, _ = auth_svc.create_access_token(
        user_data["id"],
        user_data["email"],
        expires_delta=timedelta(seconds=-10),
    )
    me_expired = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert me_expired.status_code == 401
    assert "expired" in me_expired.json()["detail"].lower()


def test_inactive_or_deleted_user_rejected(isolated_auth_env: Path):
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

    with db_svc.get_db_connection(isolated_auth_env) as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))

    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    login_inactive = client.post(
        "/api/auth/login",
        json={"email": "deactivated@example.com", "password": "StrongPassword!123"},
    )
    assert login_inactive.status_code == 403


def test_operator_api_access_token_remains_independent_of_user_jwt(
    isolated_auth_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Existing API_ACCESS_TOKEN guard still protects /api/* via X-API-Key alongside user JWTs."""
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

    # Enable operator token guard just as configured in production deployments
    monkeypatch.setattr(
        "app.security.settings",
        replace(app_config.settings, api_access_token="operator_secret_key", rate_limit_enabled=False),
    )

    # Without X-API-Key, even a valid user JWT cannot bypass the operator guard on /api/auth/me
    blocked = client.get("/api/auth/me", headers={"Authorization": f"Bearer {user_jwt}"})
    assert blocked.status_code == 401

    # With X-API-Key + Authorization Bearer user JWT, both layers succeed independently
    allowed = client.get(
        "/api/auth/me",
        headers={
            "X-API-Key": "operator_secret_key",
            "Authorization": f"Bearer {user_jwt}",
        },
    )
    assert allowed.status_code == 200
    assert allowed.json()["email"] == "operator_coexist@example.com"


def test_local_jwt_secret_persists_when_env_secret_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_file = tmp_path / "local_data" / "codebase_rag.sqlite3"
    monkeypatch.setattr(
        "app.config.settings",
        replace(
            app_config.settings,
            app_data_dir=str(tmp_path / "local_data"),
            sqlite_db_path=str(db_file),
            auth_secret_key="",
        ),
    )

    user, token, _ = auth_svc.register_user("autosecret@example.com", "StrongPassword!123", "Auto Secret")
    secret_file = db_file.parent / ".auth_secret_key"
    assert secret_file.exists()

    # Clear in-memory secret cache to simulate server restart and verify token remains valid
    auth_svc._LOCAL_SECRET_CACHE.clear()
    decoded = auth_svc.decode_access_token(token)
    assert decoded["sub"] == user.id


def test_forgot_and_reset_password_end_to_end_with_mocked_smtp(
    isolated_auth_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    sent_messages: list = []

    class _FakeSMTP:
        def __init__(self, host, port, timeout=10):
            self.host = host
            self.port = port
            self.timeout = timeout
            self.started_tls = False
            self.logged_in = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starttls(self, context=None):
            self.started_tls = True

        def login(self, user, password):
            self.logged_in = (user, password)

        def send_message(self, msg):
            sent_messages.append(msg)

    smtp_settings = replace(
        app_config.settings,
        app_data_dir=str(isolated_auth_env.parent),
        sqlite_db_path=str(isolated_auth_env),
        auth_secret_key="unit-test-jwt-secret-key-at-least-32-bytes-long",
        smtp_host="smtp.example.local",
        smtp_port=587,
        smtp_username="mailer@example.local",
        smtp_password="smtp_secret_password",
        smtp_from_email="no-reply@example.local",
        smtp_use_tls=True,
        smtp_use_ssl=False,
        frontend_base_url="http://localhost:5174",
        rate_limit_enabled=False,
        api_access_token="",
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

    # 1. Unknown email gets neutral 200 without sending any email or returning a token
    unknown_resp = client.post(
        "/api/auth/forgot-password",
        json={"email": "nonexistent@example.com"},
    )
    assert unknown_resp.status_code == 200
    assert "token" not in unknown_resp.json()
    assert len(sent_messages) == 0

    # 2. Known email triggers email dispatch and stores ONLY hashed token in SQLite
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
    with db_svc.get_db_connection(isolated_auth_env) as conn:
        rows = conn.execute(
            "SELECT token_hash, used_at FROM password_reset_tokens WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]["token_hash"] == expected_hash
    assert rows[0]["token_hash"] != raw_token
    assert rows[0]["used_at"] is None

    # 3. Reset password with captured token succeeds
    reset_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_token, "new_password": "NewStrongPassword!456"},
    )
    assert reset_resp.status_code == 200
    assert "reset successfully" in reset_resp.json()["message"].lower()

    # 4. Old password is rejected; new password logs in cleanly
    old_login = client.post(
        "/api/auth/login",
        json={"email": "resetuser@example.com", "password": "OldPassword!123"},
    )
    assert old_login.status_code == 401

    new_login = client.post(
        "/api/auth/login",
        json={"email": "resetuser@example.com", "password": "NewStrongPassword!456"},
    )
    assert new_login.status_code == 200
    new_jwt = new_login.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_jwt}"}).status_code == 200

    # 5. Single-use invalidation: reusing same token must fail with 400
    reuse_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_token, "new_password": "AnotherPassword!789"},
    )
    assert reuse_resp.status_code == 400
    assert "invalid or expired" in reuse_resp.json()["detail"].lower()


def test_reset_password_rejects_expired_invalid_and_superseded_tokens(
    isolated_auth_env: Path,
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

    # 1. Expired reset token must be rejected
    auth_svc.request_password_reset(
        "expiry@example.com",
        custom_db_path=isolated_auth_env,
        expires_delta=timedelta(seconds=-5),
    )
    expired_token = sent_tokens.pop()
    exp_resp = client.post(
        "/api/auth/reset-password",
        json={"token": expired_token, "new_password": "UpdatedPassword!456"},
    )
    assert exp_resp.status_code == 400
    assert "invalid or expired" in exp_resp.json()["detail"].lower()

    # 2. Issuing a new reset token invalidates previous unused tokens
    assert client.post("/api/auth/forgot-password", json={"email": "expiry@example.com"}).status_code == 200
    first_token = sent_tokens.pop()
    assert client.post("/api/auth/forgot-password", json={"email": "expiry@example.com"}).status_code == 200
    second_token = sent_tokens.pop()
    assert first_token != second_token

    superseded_resp = client.post(
        "/api/auth/reset-password",
        json={"token": first_token, "new_password": "UpdatedPassword!456"},
    )
    assert superseded_resp.status_code == 400

    # 3. Unknown forged token fails cleanly
    forged_resp = client.post(
        "/api/auth/reset-password",
        json={"token": "completely-forged-token-value", "new_password": "UpdatedPassword!456"},
    )
    assert forged_resp.status_code == 400

    # 4. Latest valid token still succeeds
    ok_resp = client.post(
        "/api/auth/reset-password",
        json={"token": second_token, "new_password": "UpdatedPassword!456"},
    )
    assert ok_resp.status_code == 200


def test_forgot_password_handles_missing_or_failing_smtp_without_leaking_tokens(
    isolated_auth_env: Path,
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

    # 1. Unconfigured SMTP (smtp_host="") returns neutral 200 cleanly without raising 500
    no_smtp = replace(
        app_config.settings,
        app_data_dir=str(isolated_auth_env.parent),
        sqlite_db_path=str(isolated_auth_env),
        smtp_host="",
        rate_limit_enabled=False,
        api_access_token="",
    )
    monkeypatch.setattr("app.config.settings", no_smtp)
    monkeypatch.setattr("app.security.settings", no_smtp)
    resp_unconfigured = client.post("/api/auth/forgot-password", json={"email": "smtpguard@example.com"})
    assert resp_unconfigured.status_code == 200
    assert "token" not in resp_unconfigured.json()

    # 2. SMTP failure invalidates the undelivered token and preserves neutral 200 response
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

    with db_svc.get_db_connection(isolated_auth_env) as conn:
        active_tokens = conn.execute(
            "SELECT COUNT(*) FROM password_reset_tokens WHERE user_id = ? AND used_at IS NULL",
            (user_id,),
        ).fetchone()[0]
    assert active_tokens == 0
