"""Authentication service: salted scrypt hashing, HS256 JWTs, and FastAPI user deps."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
from urllib.parse import quote
import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app import config as app_config
from app.schemas import UserResponse
from app.services.database import get_db_connection, get_db_path

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024
_SALT_BYTES = 16

_SECRET_LOCK = threading.Lock()
_LOCAL_SECRET_CACHE: dict[str, str] = {}
_MEMORY_FALLBACK_SECRET = secrets.token_urlsafe(48)

_bearer_scheme = HTTPBearer(auto_error=False)


class DuplicateEmailError(Exception):
    """Raised when attempting to register an already existing email address."""


class InvalidCredentialsError(Exception):
    """Raised when email or password verification fails."""


class InactiveAccountError(Exception):
    """Raised when an authenticated account is deactivated."""


class InvalidTokenError(Exception):
    """Raised when a bearer token is malformed, untrusted, or has wrong claims."""


class TokenExpiredError(InvalidTokenError):
    """Raised when a verified bearer token is past its expiration timestamp."""


class InvalidResetTokenError(Exception):
    """Raised when a password reset token is invalid, expired, or already used."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise InvalidTokenError("Invalid authentication token.")
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode((segment + padding).encode("ascii"))
    except Exception as exc:
        raise InvalidTokenError("Invalid authentication token.") from exc


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted hashlib.scrypt."""
    if not password:
        raise ValueError("Password must not be empty.")
    salt = os.urandom(_SALT_BYTES)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64url_encode(salt)}${_b64url_encode(dk)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salted scrypt hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = _b64url_decode(parts[4])
        expected_dk = _b64url_decode(parts[5])
    except Exception:
        return False

    if n <= 1 or r <= 0 or p <= 0 or not salt or not expected_dk:
        return False

    try:
        computed_dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected_dk),
        )
    except Exception:
        return False
    return hmac.compare_digest(computed_dk, expected_dk)


# Precompute one dummy hash at import time so unknown-email login attempts perform constant work
_DUMMY_PASSWORD_HASH = hash_password("dummy-timing-calibration-password-!#0")


def get_jwt_secret(custom_db_path: str | Path | None = None) -> str:
    """Resolve the HMAC-SHA256 signing secret from env or persistent data dir."""
    configured = (app_config.settings.auth_secret_key or "").strip()
    if configured and configured != "your_auth_secret_key_here":
        return configured

    db_path = get_db_path(custom_db_path)
    if str(db_path) == ":memory:":
        return _MEMORY_FALLBACK_SECRET

    secret_file = db_path.parent / ".auth_secret_key"
    cache_key = str(secret_file.resolve())
    cached = _LOCAL_SECRET_CACHE.get(cache_key)
    if cached:
        return cached

    with _SECRET_LOCK:
        cached = _LOCAL_SECRET_CACHE.get(cache_key)
        if cached:
            return cached
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        if secret_file.exists():
            existing = secret_file.read_text(encoding="utf-8").strip()
            if existing:
                _LOCAL_SECRET_CACHE[cache_key] = existing
                return existing

        generated = secrets.token_urlsafe(48)
        secret_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        _LOCAL_SECRET_CACHE[cache_key] = generated
        return generated


def create_access_token(
    user_id: str,
    email: str,
    *,
    expires_delta: timedelta | None = None,
    secret_key: str | None = None,
    custom_db_path: str | Path | None = None,
) -> tuple[str, int]:
    """Create a signed RFC 7519 HS256 JWT access token and return (token, expires_in_seconds)."""
    if expires_delta is None:
        minutes = max(1, int(app_config.settings.auth_access_token_expire_minutes))
        expires_delta = timedelta(minutes=minutes)

    now_ts = int(time.time())
    exp_ts = now_ts + int(expires_delta.total_seconds())
    ttl_seconds = max(0, exp_ts - now_ts)

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "type": "access",
        "iat": now_ts,
        "exp": exp_ts,
        "jti": secrets.token_hex(12),
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    secret = secret_key if secret_key is not None else get_jwt_secret(custom_db_path)
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"
    return token, ttl_seconds


def decode_access_token(
    token: str,
    *,
    secret_key: str | None = None,
    custom_db_path: str | Path | None = None,
) -> dict:
    """Validate HS256 signature, required claims, and expiration on a JWT access token."""
    if not token or not isinstance(token, str):
        raise InvalidTokenError("Invalid authentication token.")

    segments = token.strip().split(".")
    if len(segments) != 3 or not all(segments):
        raise InvalidTokenError("Invalid authentication token.")

    header_b64, payload_b64, sig_b64 = segments

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    except InvalidTokenError:
        raise
    except Exception as exc:
        raise InvalidTokenError("Invalid authentication token.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise InvalidTokenError("Unsupported or invalid authentication token header.")

    secret = secret_key if secret_key is not None else get_jwt_secret(custom_db_path)
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    provided_sig = _b64url_decode(sig_b64)

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise InvalidTokenError("Invalid authentication token signature.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise InvalidTokenError("Invalid authentication token payload.") from exc

    if not isinstance(payload, dict):
        raise InvalidTokenError("Invalid authentication token payload.")
    if payload.get("type") != "access":
        raise InvalidTokenError("Invalid authentication token type.")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise InvalidTokenError("Invalid authentication token subject.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise InvalidTokenError("Authentication token missing expiration.")
    if time.time() >= float(exp):
        raise TokenExpiredError("Access token has expired.")

    return payload


def _row_to_user_response(row: sqlite3.Row) -> UserResponse:
    return UserResponse(
        id=str(row["id"]),
        email=str(row["email"]),
        full_name=str(row["full_name"]),
        bio=str(row["bio"] or ""),
        is_active=bool(row["is_active"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def register_user(
    email: str,
    password: str,
    full_name: str,
    *,
    custom_db_path: str | Path | None = None,
) -> tuple[UserResponse, str, int]:
    """Create a new user with salted scrypt password hash and issue an access token."""
    normalized_email = email.strip().lower()
    cleaned_name = full_name.strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)

    with get_db_connection(custom_db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
            (normalized_email,),
        ).fetchone()
        if existing is not None:
            raise DuplicateEmailError("An account with this email already exists.")

        try:
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, bio, password_hash, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, normalized_email, cleaned_name, "", pw_hash, 1, now_iso, now_iso),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateEmailError("An account with this email already exists.") from exc

        row = conn.execute(
            "SELECT id, email, full_name, bio, is_active, created_at, updated_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

    assert row is not None
    user = _row_to_user_response(row)
    token, expires_in = create_access_token(user.id, user.email, custom_db_path=custom_db_path)
    return user, token, expires_in


def authenticate_user(
    email: str,
    password: str,
    *,
    custom_db_path: str | Path | None = None,
) -> tuple[UserResponse, str, int]:
    """Verify email and password, returning user profile and signed JWT."""
    normalized_email = email.strip().lower()
    with get_db_connection(custom_db_path) as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, bio, password_hash, is_active, created_at, updated_at
            FROM users
            WHERE LOWER(email) = LOWER(?)
            """,
            (normalized_email,),
        ).fetchone()

    if row is None:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        raise InvalidCredentialsError("Invalid email or password.")

    if not verify_password(password, str(row["password_hash"])):
        raise InvalidCredentialsError("Invalid email or password.")

    if not bool(row["is_active"]):
        raise InactiveAccountError("This account has been deactivated.")

    user = _row_to_user_response(row)
    token, expires_in = create_access_token(user.id, user.email, custom_db_path=custom_db_path)
    return user, token, expires_in


def get_user_by_id(
    user_id: str,
    *,
    custom_db_path: str | Path | None = None,
) -> UserResponse | None:
    """Fetch a user by ID without exposing credentials."""
    with get_db_connection(custom_db_path) as conn:
        row = conn.execute(
            "SELECT id, email, full_name, bio, is_active, created_at, updated_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        return None
    return _row_to_user_response(row)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> UserResponse:
    """FastAPI dependency enforcing a valid JWT Bearer access token."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        raise _unauthorized("Authentication credentials were not provided.")

    try:
        payload = decode_access_token(credentials.credentials.strip())
    except TokenExpiredError as exc:
        raise _unauthorized(str(exc)) from exc
    except InvalidTokenError as exc:
        raise _unauthorized(str(exc)) from exc

    user = get_user_by_id(str(payload["sub"]))
    if user is None or not user.is_active:
        raise _unauthorized("Authenticated user account not found or inactive.")
    return user


def get_optional_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> UserResponse | None:
    """FastAPI dependency returning authenticated user if Bearer token is sent, else None."""
    if credentials is None:
        return None
    return get_current_user(credentials)


def hash_reset_token(raw_token: str) -> str:
    """Hash a high-entropy password reset token with SHA-256 before persistence/lookup."""
    cleaned = raw_token.strip()
    if not cleaned:
        raise ValueError("Reset token must not be empty.")
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def send_password_reset_email(
    *,
    to_email: str,
    full_name: str,
    raw_token: str,
    expires_minutes: int,
) -> bool:
    """Send password reset instructions using configured SMTP settings.

    Returns True when delivered via SMTP, False when SMTP is not configured.
    Raises smtplib.SMTPException or OSError if delivery is attempted and fails.
    """
    settings = app_config.settings
    smtp_host = (settings.smtp_host or "").strip()
    if not smtp_host:
        logger.warning("SMTP_HOST is not configured; password reset email dispatch was skipped.")
        return False

    sender = (settings.smtp_from_email or settings.smtp_username or "no-reply@codebase-rag.local").strip()
    base_url = (settings.frontend_base_url or "http://localhost:5174").strip().rstrip("/")
    reset_link = f"{base_url}/?mode=reset-password&token={quote(raw_token, safe='')}"

    msg = EmailMessage()
    msg["Subject"] = "Reset your Codebase-RAG password"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        f"Hello {full_name},\n\n"
        "We received a request to reset your Codebase-RAG password.\n\n"
        f"Reset Link: {reset_link}\n"
        f"Reset Token: {raw_token}\n\n"
        f"This single-use reset token expires in {expires_minutes} minutes.\n"
        "If you did not request a password reset, you can safely ignore this email.\n"
    )

    port = int(settings.smtp_port)
    timeout = max(1, int(settings.smtp_timeout_seconds))
    username = (settings.smtp_username or "").strip()
    password = settings.smtp_password or ""
    tls_context = ssl.create_default_context()

    if settings.smtp_use_ssl:
        with smtplib.SMTP_SSL(smtp_host, port, timeout=timeout, context=tls_context) as server:
            if username:
                server.login(username, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(smtp_host, port, timeout=timeout) as server:
            if settings.smtp_use_tls:
                server.starttls(context=tls_context)
            if username:
                server.login(username, password)
            server.send_message(msg)

    return True


def request_password_reset(
    email: str,
    *,
    custom_db_path: str | Path | None = None,
    expires_delta: timedelta | None = None,
) -> None:
    """Create a hashed single-use reset token for an active user and attempt SMTP email dispatch.

    Always completes cleanly without returning tokens or leaking whether an email exists.
    """
    normalized_email = email.strip().lower()
    with get_db_connection(custom_db_path) as conn:
        row = conn.execute(
            "SELECT id, email, full_name, is_active FROM users WHERE LOWER(email) = LOWER(?)",
            (normalized_email,),
        ).fetchone()
        if row is None or not bool(row["is_active"]):
            return

        user_id = str(row["id"])
        user_email = str(row["email"])
        full_name = str(row["full_name"])

        raw_token = secrets.token_urlsafe(32)
        token_hash = hash_reset_token(raw_token)
        now_dt = datetime.now(timezone.utc)
        ttl_minutes = max(1, int(app_config.settings.password_reset_token_expire_minutes))
        effective_delta = expires_delta if expires_delta is not None else timedelta(minutes=ttl_minutes)
        expires_dt = now_dt + effective_delta
        now_iso = now_dt.isoformat()
        token_id = uuid.uuid4().hex

        conn.execute(
            "UPDATE password_reset_tokens SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
            (now_iso, user_id),
        )
        conn.execute(
            """
            INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, used_at, created_at)
            VALUES (?, ?, ?, ?, NULL, ?)
            """,
            (token_id, user_id, token_hash, expires_dt.isoformat(), now_iso),
        )

    try:
        send_password_reset_email(
            to_email=user_email,
            full_name=full_name,
            raw_token=raw_token,
            expires_minutes=ttl_minutes,
        )
    except (smtplib.SMTPException, OSError) as exc:
        logger.error(
            "Failed sending password reset email for user_id=%s (%s).",
            user_id,
            type(exc).__name__,
        )
        # Invalidate undelivered token rather than leaving an orphaned token active
        with get_db_connection(custom_db_path) as conn:
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE id = ? AND used_at IS NULL",
                (datetime.now(timezone.utc).isoformat(), token_id),
            )


def reset_password_with_token(
    raw_token: str,
    new_password: str,
    *,
    custom_db_path: str | Path | None = None,
) -> None:
    """Validate a single-use non-expired reset token and replace the user's password hash."""
    cleaned_token = raw_token.strip()
    if not cleaned_token:
        raise InvalidResetTokenError("Invalid or expired password reset token.")

    token_hash = hash_reset_token(cleaned_token)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    new_hash = hash_password(new_password)

    with get_db_connection(custom_db_path) as conn:
        row = conn.execute(
            """
            SELECT t.id AS token_id, t.user_id, t.expires_at, t.used_at, u.is_active
            FROM password_reset_tokens t
            JOIN users u ON u.id = t.user_id
            WHERE t.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()

        if row is None or row["used_at"] is not None:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        try:
            expires_dt = datetime.fromisoformat(str(row["expires_at"]))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise InvalidResetTokenError("Invalid or expired password reset token.") from exc

        if now_dt >= expires_dt:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        if not bool(row["is_active"]):
            raise InactiveAccountError("This account has been deactivated.")

        token_id = str(row["token_id"])
        user_id = str(row["user_id"])

        cur = conn.execute(
            "UPDATE password_reset_tokens SET used_at = ? WHERE id = ? AND used_at IS NULL",
            (now_iso, token_id),
        )
        if cur.rowcount != 1:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        conn.execute(
            "UPDATE password_reset_tokens SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
            (now_iso, user_id),
        )
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now_iso, user_id),
        )
