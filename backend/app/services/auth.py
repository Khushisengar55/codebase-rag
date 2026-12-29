"""Authentication service: salted scrypt hashing, HS256 JWTs, and PostgreSQL persistence."""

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
import ssl
import threading
import time
from typing import Any
from urllib.parse import quote
import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app import config as app_config
from app.schemas import UserResponse
from app.services.database import (
    PasswordResetTokenModel,
    SavedProjectModel,
    UserModel,
    get_db_session,
)

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024
_SALT_BYTES = 16

_SECRET_LOCK = threading.Lock()
_LOCAL_SECRET_CACHE: dict[str, str] = {}

_bearer_scheme = HTTPBearer(auto_error=False)
DEFAULT_TOKEN_VERSION: int = 1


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


class DuplicateRepositoryOwnershipError(Exception):
    """Raised when attempting to register or claim an already owned repo_id."""


class LegacyRepositoryNotFoundError(Exception):
    """Raised when attempting to claim a legacy repo_id absent from ChromaDB."""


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


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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


def get_jwt_secret(secret_dir: str | Path | None = None) -> str:
    """Resolve the HMAC-SHA256 signing secret from AUTH_SECRET_KEY or persistent app_data_dir."""
    configured = (app_config.settings.auth_secret_key or "").strip()
    if configured and configured != "your_auth_secret_key_here":
        return configured

    base_dir = (
        Path(secret_dir)
        if secret_dir is not None
        else Path((app_config.settings.app_data_dir or "./data").strip() or "./data")
    )
    secret_file = base_dir / ".auth_secret_key"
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
    token_version: int = DEFAULT_TOKEN_VERSION,
    expires_delta: timedelta | None = None,
    secret_key: str | None = None,
    secret_dir: str | Path | None = None,
) -> tuple[str, int]:
    """Create a signed RFC 7519 HS256 JWT access token and return (token, expires_in_seconds)."""
    if isinstance(token_version, bool) or not isinstance(token_version, int) or token_version < 1:
        raise ValueError("token_version must be a positive integer.")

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
        "token_version": int(token_version),
        "iat": now_ts,
        "exp": exp_ts,
        "jti": secrets.token_hex(12),
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    secret = secret_key if secret_key is not None else get_jwt_secret(secret_dir)
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"
    return token, ttl_seconds


def decode_access_token(
    token: str,
    *,
    secret_key: str | None = None,
    secret_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate HS256 signature, required claims, expiration, and token_version on a JWT access token."""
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

    secret = secret_key if secret_key is not None else get_jwt_secret(secret_dir)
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

    token_version = payload.get("token_version")
    if isinstance(token_version, bool) or not isinstance(token_version, int) or token_version < 1:
        raise InvalidTokenError("Authentication token missing or invalid token version.")

    return payload


def _model_to_user_response(model: UserModel) -> UserResponse:
    return UserResponse(
        id=str(model.id),
        email=str(model.email),
        full_name=str(model.full_name),
        bio=str(model.bio or ""),
        is_active=bool(model.is_active),
        created_at=_ensure_utc(model.created_at).isoformat(),
        updated_at=_ensure_utc(model.updated_at).isoformat(),
    )


def register_user(
    email: str,
    password: str,
    full_name: str,
    *,
    custom_db_url: str | None = None,
) -> tuple[UserResponse, str, int]:
    """Create a new user in PostgreSQL with salted scrypt password hash and issue JWT."""
    normalized_email = email.strip().lower()
    cleaned_name = full_name.strip()
    now_dt = datetime.now(timezone.utc)
    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)

    with get_db_session(custom_db_url) as session:
        existing_id = session.execute(
            select(UserModel.id).where(func.lower(UserModel.email) == normalized_email)
        ).scalar_one_or_none()
        if existing_id is not None:
            raise DuplicateEmailError("An account with this email already exists.")

        user_row = UserModel(
            id=user_id,
            email=normalized_email,
            full_name=cleaned_name,
            bio="",
            password_hash=pw_hash,
            token_version=DEFAULT_TOKEN_VERSION,
            is_active=True,
            created_at=now_dt,
            updated_at=now_dt,
        )
        session.add(user_row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise DuplicateEmailError("An account with this email already exists.") from exc

        user = _model_to_user_response(user_row)
        user_token_version = int(user_row.token_version)

    token, expires_in = create_access_token(
        user.id,
        user.email,
        token_version=user_token_version,
    )
    return user, token, expires_in


def authenticate_user(
    email: str,
    password: str,
    *,
    custom_db_url: str | None = None,
) -> tuple[UserResponse, str, int]:
    """Verify email and password against PostgreSQL, returning user profile and signed JWT."""
    normalized_email = email.strip().lower()
    with get_db_session(custom_db_url) as session:
        row = session.execute(
            select(UserModel).where(func.lower(UserModel.email) == normalized_email)
        ).scalar_one_or_none()

        if row is None:
            verify_password(password, _DUMMY_PASSWORD_HASH)
            raise InvalidCredentialsError("Invalid email or password.")

        if not verify_password(password, str(row.password_hash)):
            raise InvalidCredentialsError("Invalid email or password.")

        if not bool(row.is_active):
            raise InactiveAccountError("This account has been deactivated.")

        user = _model_to_user_response(row)
        user_token_version = int(row.token_version)

    token, expires_in = create_access_token(
        user.id,
        user.email,
        token_version=user_token_version,
    )
    return user, token, expires_in


def get_user_with_token_version(
    user_id: str,
    *,
    custom_db_url: str | None = None,
) -> tuple[UserResponse, int] | None:
    """Fetch a user profile and current token_version from PostgreSQL without exposing credentials."""
    clean_id = (user_id or "").strip()
    if not clean_id:
        return None
    with get_db_session(custom_db_url) as session:
        row = session.get(UserModel, clean_id)
        if row is None:
            return None
        return _model_to_user_response(row), int(row.token_version)


def get_user_by_id(
    user_id: str,
    *,
    custom_db_url: str | None = None,
) -> UserResponse | None:
    """Fetch a user from PostgreSQL by ID without exposing credentials."""
    record = get_user_with_token_version(user_id, custom_db_url=custom_db_url)
    return record[0] if record is not None else None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> UserResponse:
    """FastAPI dependency enforcing a valid, unrevoked JWT Bearer access token."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        raise _unauthorized("Authentication credentials were not provided.")

    try:
        payload = decode_access_token(credentials.credentials.strip())
    except TokenExpiredError as exc:
        raise _unauthorized(str(exc)) from exc
    except InvalidTokenError as exc:
        raise _unauthorized(str(exc)) from exc

    record = get_user_with_token_version(str(payload["sub"]))
    if record is None:
        raise _unauthorized("Authenticated user account not found or inactive.")
    user, current_token_version = record
    if not user.is_active:
        raise _unauthorized("Authenticated user account not found or inactive.")

    token_version = payload.get("token_version")
    if (
        isinstance(token_version, bool)
        or not isinstance(token_version, int)
        or token_version < 1
        or token_version != current_token_version
    ):
        raise _unauthorized("Authentication token has been revoked or is invalid.")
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
    custom_db_url: str | None = None,
    expires_delta: timedelta | None = None,
) -> None:
    """Create a hashed single-use reset token in PostgreSQL and attempt SMTP dispatch."""
    normalized_email = email.strip().lower()
    with get_db_session(custom_db_url) as session:
        user_row = session.execute(
            select(UserModel).where(func.lower(UserModel.email) == normalized_email)
        ).scalar_one_or_none()
        if user_row is None or not bool(user_row.is_active):
            return

        user_id = str(user_row.id)
        user_email = str(user_row.email)
        full_name = str(user_row.full_name)

        raw_token = secrets.token_urlsafe(32)
        token_hash = hash_reset_token(raw_token)
        now_dt = datetime.now(timezone.utc)
        ttl_minutes = max(1, int(app_config.settings.password_reset_token_expire_minutes))
        effective_delta = expires_delta if expires_delta is not None else timedelta(minutes=ttl_minutes)
        expires_dt = now_dt + effective_delta
        token_id = uuid.uuid4().hex

        session.execute(
            update(PasswordResetTokenModel)
            .where(
                PasswordResetTokenModel.user_id == user_id,
                PasswordResetTokenModel.used_at.is_(None),
            )
            .values(used_at=now_dt)
        )
        session.add(
            PasswordResetTokenModel(
                id=token_id,
                user_id=user_id,
                token_hash=token_hash,
                expires_at=expires_dt,
                used_at=None,
                created_at=now_dt,
            )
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
        with get_db_session(custom_db_url) as session:
            session.execute(
                update(PasswordResetTokenModel)
                .where(
                    PasswordResetTokenModel.id == token_id,
                    PasswordResetTokenModel.used_at.is_(None),
                )
                .values(used_at=datetime.now(timezone.utc))
            )


def reset_password_with_token(
    raw_token: str,
    new_password: str,
    *,
    custom_db_url: str | None = None,
) -> None:
    """Validate a single-use non-expired reset token in PostgreSQL and update password."""
    cleaned_token = raw_token.strip()
    if not cleaned_token:
        raise InvalidResetTokenError("Invalid or expired password reset token.")

    token_hash = hash_reset_token(cleaned_token)
    now_dt = datetime.now(timezone.utc)
    new_hash = hash_password(new_password)

    with get_db_session(custom_db_url) as session:
        joined = session.execute(
            select(PasswordResetTokenModel, UserModel)
            .join(UserModel, UserModel.id == PasswordResetTokenModel.user_id)
            .where(PasswordResetTokenModel.token_hash == token_hash)
        ).first()

        if joined is None:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        token_row, user_row = joined
        if token_row.used_at is not None:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        expires_dt = _ensure_utc(token_row.expires_at)
        if now_dt >= expires_dt:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        if not bool(user_row.is_active):
            raise InactiveAccountError("This account has been deactivated.")

        res = session.execute(
            update(PasswordResetTokenModel)
            .where(
                PasswordResetTokenModel.id == token_row.id,
                PasswordResetTokenModel.used_at.is_(None),
            )
            .values(used_at=now_dt)
        )
        if res.rowcount != 1:
            raise InvalidResetTokenError("Invalid or expired password reset token.")

        session.execute(
            update(PasswordResetTokenModel)
            .where(
                PasswordResetTokenModel.user_id == user_row.id,
                PasswordResetTokenModel.used_at.is_(None),
            )
            .values(used_at=now_dt)
        )
        res_user = session.execute(
            update(UserModel)
            .where(UserModel.id == user_row.id)
            .values(
                password_hash=new_hash,
                token_version=UserModel.token_version + 1,
                updated_at=now_dt,
            )
        )
        if res_user.rowcount != 1:
            raise InvalidResetTokenError("Invalid or expired password reset token.")


def _derive_repo_display_name(repo_url: str, repo_id: str) -> str:
    """Derive a clean UI/metadata display name from repo_url or repo_id."""
    cleaned = (repo_url or "").strip().rstrip("/")
    if cleaned.startswith("local://"):
        name = cleaned[len("local://") :].strip()
        return name or repo_id
    if cleaned.startswith("https://github.com/"):
        path_part = cleaned[len("https://github.com/") :]
        if path_part.endswith(".git"):
            path_part = path_part[:-4]
        return path_part or repo_id
    return cleaned or repo_id


def _model_to_project_record(model: SavedProjectModel) -> dict[str, Any]:
    """Convert a SavedProjectModel ORM entity into a normalized dictionary."""
    raw_langs = model.language_counts
    language_counts = dict(raw_langs) if isinstance(raw_langs, dict) else {}
    return {
        "id": str(model.id),
        "user_id": str(model.user_id),
        "repo_id": str(model.repo_id),
        "repo_url": str(model.repo_url),
        "source_mode": str(model.source_mode),
        "display_name": str(model.display_name),
        "total_files_discovered": int(model.total_files_discovered),
        "supported_files": int(model.supported_files),
        "ignored_files": int(model.ignored_files),
        "files_processed": int(model.files_processed),
        "total_chunks": int(model.total_chunks),
        "indexed_chunks": int(model.indexed_chunks),
        "language_counts": language_counts,
        "indexing_status": str(model.indexing_status),
        "created_at": _ensure_utc(model.created_at).isoformat(),
        "updated_at": _ensure_utc(model.updated_at).isoformat(),
    }


def _repo_not_found_error(repo_id: str) -> HTTPException:
    """Build a uniform HTTP 404 exception to prevent repository enumeration."""
    detail = f"Repository '{repo_id}' not found." if repo_id else "Repository not found."
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=detail,
    )


def register_project_owner(
    repo_id: str,
    user_id: str,
    *,
    repo_url: str = "",
    source_mode: str = "github",
    display_name: str = "",
    total_files_discovered: int = 0,
    supported_files: int = 0,
    ignored_files: int = 0,
    files_processed: int = 0,
    total_chunks: int = 0,
    indexed_chunks: int = 0,
    language_counts: dict[str, int] | None = None,
    indexing_status: str = "queued",
    custom_db_url: str | None = None,
) -> dict[str, Any]:
    """Persist durable single-owner mapping for repo_id in PostgreSQL saved_projects."""
    clean_repo_id = (repo_id or "").strip()
    clean_user_id = (user_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id must not be empty.")
    if not clean_user_id:
        raise ValueError("user_id must not be empty.")

    clean_url = (repo_url or "").strip()
    clean_mode = (source_mode or "github").strip() or "github"
    clean_display = (display_name or "").strip() or _derive_repo_display_name(clean_url, clean_repo_id)
    clean_status = (indexing_status or "queued").strip() or "queued"
    clean_langs = {str(k): int(v) for k, v in (language_counts or {}).items()}
    now_dt = datetime.now(timezone.utc)
    project_pk = uuid.uuid4().hex

    with get_db_session(custom_db_url) as session:
        user_row = session.get(UserModel, clean_user_id)
        if user_row is None:
            raise ValueError("Owner user account does not exist.")
        if not bool(user_row.is_active):
            raise InactiveAccountError("This account has been deactivated.")

        existing = session.execute(
            select(SavedProjectModel.user_id).where(SavedProjectModel.repo_id == clean_repo_id)
        ).scalar_one_or_none()
        if existing is not None:
            raise DuplicateRepositoryOwnershipError(
                f"Repository '{clean_repo_id}' already has an owner."
            )

        project_row = SavedProjectModel(
            id=project_pk,
            user_id=clean_user_id,
            repo_id=clean_repo_id,
            repo_url=clean_url,
            source_mode=clean_mode,
            display_name=clean_display,
            total_files_discovered=int(total_files_discovered),
            supported_files=int(supported_files),
            ignored_files=int(ignored_files),
            files_processed=int(files_processed),
            total_chunks=int(total_chunks),
            indexed_chunks=int(indexed_chunks),
            language_counts=clean_langs,
            indexing_status=clean_status,
            created_at=now_dt,
            updated_at=now_dt,
        )
        session.add(project_row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise DuplicateRepositoryOwnershipError(
                f"Repository '{clean_repo_id}' already has an owner."
            ) from exc

        return _model_to_project_record(project_row)


def update_project_index_status(
    repo_id: str,
    *,
    user_id: str | None = None,
    indexing_status: str | None = None,
    total_files_discovered: int | None = None,
    supported_files: int | None = None,
    ignored_files: int | None = None,
    files_processed: int | None = None,
    total_chunks: int | None = None,
    indexed_chunks: int | None = None,
    language_counts: dict[str, int] | None = None,
    custom_db_url: str | None = None,
) -> bool:
    """Update status/count metadata on an existing owned PostgreSQL project row."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        return False

    clean_user_id: str | None = None
    if user_id is not None:
        clean_user_id = user_id.strip()
        if not clean_user_id:
            return False

    values: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
    if indexing_status is not None:
        values["indexing_status"] = indexing_status.strip() or "pending"
    if total_files_discovered is not None:
        values["total_files_discovered"] = int(total_files_discovered)
    if supported_files is not None:
        values["supported_files"] = int(supported_files)
    if ignored_files is not None:
        values["ignored_files"] = int(ignored_files)
    if files_processed is not None:
        values["files_processed"] = int(files_processed)
    if total_chunks is not None:
        values["total_chunks"] = int(total_chunks)
    if indexed_chunks is not None:
        values["indexed_chunks"] = int(indexed_chunks)
    if language_counts is not None:
        values["language_counts"] = {str(k): int(v) for k, v in language_counts.items()}

    stmt = update(SavedProjectModel).where(SavedProjectModel.repo_id == clean_repo_id)
    if clean_user_id is not None:
        stmt = stmt.where(SavedProjectModel.user_id == clean_user_id)

    with get_db_session(custom_db_url) as session:
        res = session.execute(stmt.values(**values))
        return res.rowcount > 0


def get_repo_owner(
    repo_id: str,
    *,
    custom_db_url: str | None = None,
) -> str | None:
    """Return the durable user_id owner for *repo_id*, or None if unowned/unknown."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        return None
    with get_db_session(custom_db_url) as session:
        owner = session.execute(
            select(SavedProjectModel.user_id).where(SavedProjectModel.repo_id == clean_repo_id)
        ).scalar_one_or_none()
        return str(owner) if owner is not None else None


def get_user_repo_ids(
    user_id: str,
    *,
    custom_db_url: str | None = None,
) -> set[str]:
    """Return the set of repository IDs durably owned by *user_id*."""
    clean_user_id = (user_id or "").strip()
    if not clean_user_id:
        return set()
    with get_db_session(custom_db_url) as session:
        rows = session.execute(
            select(SavedProjectModel.repo_id).where(SavedProjectModel.user_id == clean_user_id)
        ).scalars().all()
        return {str(rid) for rid in rows}


def require_repo_access(
    repo_id: str,
    user_id: str | None,
    *,
    custom_db_url: str | None = None,
) -> str:
    """Enforce fail-closed repository ownership using PostgreSQL as durable truth.

    Returns the verified owning user_id. Raises HTTP 404 for empty, missing,
    unowned legacy, or cross-user repository lookups to prevent enumeration.
    """
    clean_repo_id = (repo_id or "").strip()
    clean_user_id = user_id.strip() if isinstance(user_id, str) else ""
    if not clean_repo_id or not clean_user_id:
        raise _repo_not_found_error(clean_repo_id)

    owner_id = get_repo_owner(clean_repo_id, custom_db_url=custom_db_url)
    if owner_id is None or not hmac.compare_digest(owner_id, clean_user_id):
        raise _repo_not_found_error(clean_repo_id)
    return owner_id


def claim_legacy_repository(
    repo_id: str,
    user_id: str,
    *,
    repo_url: str = "",
    display_name: str = "",
    source_mode: str = "legacy",
    vector_store: Any | None = None,
    custom_db_url: str | None = None,
) -> dict[str, Any]:
    """Explicitly assign an unowned existing ChromaDB repository to *user_id*.

    Read-only against ChromaDB: never auto-claimed, never alters collections,
    and fails if the repository already has an owner or does not exist in ChromaDB.
    """
    clean_repo_id = (repo_id or "").strip()
    clean_user_id = (user_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id must not be empty.")
    if not clean_user_id:
        raise ValueError("user_id must not be empty.")

    with get_db_session(custom_db_url) as session:
        user_row = session.get(UserModel, clean_user_id)
        if user_row is None:
            raise ValueError("Target user account does not exist.")
        if not bool(user_row.is_active):
            raise InactiveAccountError("This account has been deactivated.")

    if get_repo_owner(clean_repo_id, custom_db_url=custom_db_url) is not None:
        raise DuplicateRepositoryOwnershipError(
            f"Repository '{clean_repo_id}' already has an owner."
        )

    if vector_store is None:
        from app.services.vector_store import get_vector_store

        vector_store = get_vector_store(collection_name=app_config.settings.active_collection_name)

    chunks = vector_store.get_repo_chunks(clean_repo_id)
    if not chunks:
        raise LegacyRepositoryNotFoundError(
            f"Legacy repository '{clean_repo_id}' was not found in ChromaDB."
        )

    seen_chunk_ids: set[str] = set()
    unique_chunk_count = 0
    file_languages: dict[str, str] = {}
    for chunk in chunks:
        cid = getattr(chunk, "chunk_id", "")
        if cid and cid in seen_chunk_ids:
            continue
        if cid:
            seen_chunk_ids.add(cid)
        unique_chunk_count += 1
        fpath = (getattr(chunk, "file_path", "") or "").strip()
        if fpath and fpath not in file_languages:
            file_languages[fpath] = (getattr(chunk, "language", "") or "").strip() or "Unknown"

    language_counts: dict[str, int] = {}
    for lang in file_languages.values():
        language_counts[lang] = language_counts.get(lang, 0) + 1

    return register_project_owner(
        repo_id=clean_repo_id,
        user_id=clean_user_id,
        repo_url=(repo_url or "").strip() or f"legacy://{clean_repo_id}",
        source_mode=(source_mode or "legacy").strip() or "legacy",
        display_name=(display_name or "").strip() or clean_repo_id,
        total_files_discovered=len(file_languages),
        supported_files=len(file_languages),
        ignored_files=0,
        files_processed=len(file_languages),
        total_chunks=unique_chunk_count,
        indexed_chunks=unique_chunk_count,
        language_counts=language_counts,
        indexing_status="completed",
        custom_db_url=custom_db_url,
    )
