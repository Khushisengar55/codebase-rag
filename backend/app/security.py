"""HTTP request protection, rate limiting, and optional operator token guard."""

from __future__ import annotations

from collections import OrderedDict, deque
import hmac
import json
import math
import os
import threading
import time
from typing import Any, Awaitable, Callable

from app.config import settings


class _BodyTooLargeError(Exception):
    """Raised internally when streaming HTTP request body exceeds configured cap."""


class SlidingWindowRateLimiter:
    """Thread-safe bounded sliding-window rate limiter keyed by (scope, client_ip)."""

    def __init__(self, max_keys: int = 2048):
        self._max_keys = max(16, max_keys)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()

    def reset(self) -> None:
        """Clear all tracked rate-limit buckets."""
        with self._lock:
            self._buckets.clear()

    def check(
        self,
        scope: str,
        client_ip: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Record a request if under *limit*; return (allowed, retry_after_seconds)."""
        if limit <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - float(window_seconds)
        key = (scope, client_ip or "unknown")

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            self._buckets.move_to_end(key)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            while len(self._buckets) > self._max_keys:
                oldest_key, oldest_bucket = next(iter(self._buckets.items()))
                if oldest_key == key:
                    break
                if not oldest_bucket or oldest_bucket[-1] <= cutoff:
                    self._buckets.pop(oldest_key, None)
                else:
                    self._buckets.popitem(last=False)

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(1, int(math.ceil((oldest + float(window_seconds)) - now)))
                return False, retry_after

            bucket.append(now)
            return True, 0


_global_rate_limiter = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return the global sliding-window rate limiter instance."""
    return _global_rate_limiter


def _header_value(headers: list[tuple[bytes, bytes]], name: str) -> str:
    target = name.lower().encode("ascii")
    for k, v in headers:
        if k.lower() == target:
            return v.decode("latin-1", errors="ignore").strip()
    return ""


def extract_client_ip(
    headers: list[tuple[bytes, bytes]],
    client_tuple: tuple[str, int] | None,
    trust_proxy_headers: bool = True,
) -> str:
    """Extract client IP safely, honoring X-Forwarded-For leftmost hop behind proxies."""
    if trust_proxy_headers:
        xff = _header_value(headers, "x-forwarded-for")
        if xff:
            first_hop = xff.split(",", 1)[0].strip()
            if first_hop:
                return first_hop[:128]
        real_ip = _header_value(headers, "x-real-ip")
        if real_ip:
            return real_ip[:128]
    if client_tuple and client_tuple[0]:
        return str(client_tuple[0])[:128]
    return "unknown"


def validate_api_token(headers: list[tuple[bytes, bytes]], expected_token: str) -> bool:
    """Validate optional server-side operator API token using constant-time comparison."""
    if not expected_token:
        return True
    x_api_key = _header_value(headers, "x-api-key")
    if x_api_key and hmac.compare_digest(x_api_key, expected_token):
        return True
    auth = _header_value(headers, "authorization")
    if auth.lower().startswith("bearer "):
        bearer = auth[7:].strip()
        if bearer and hmac.compare_digest(bearer, expected_token):
            return True
    return False


def _rate_limit_rule(method: str, path: str) -> tuple[str, int, int] | None:
    """Map security-sensitive and expensive POST endpoints to (scope, limit, window_seconds)."""
    if method != "POST":
        return None
    auth_rules = {
        "/api/auth/login": ("auth_login", settings.auth_login_rate_limit_per_minute, 60),
        "/api/auth/signup": ("auth_signup", settings.auth_signup_rate_limit_per_hour, 3600),
        "/api/auth/forgot-password": (
            "auth_forgot_password",
            settings.auth_forgot_password_rate_limit_per_hour,
            3600,
        ),
        "/api/auth/reset-password": (
            "auth_reset_password",
            settings.auth_reset_password_rate_limit_per_hour,
            3600,
        ),
    }
    if path in auth_rules:
        return auth_rules[path]
    if path in (
        "/api/ingest",
        "/api/ingest/upload",
        "/api/ingest/upload/sessions",
        "/api/ingest/upload/finalize",
    ):
        return ("ingest", settings.ingest_rate_limit_per_hour, 3600)
    if path == "/api/chat":
        return ("chat", settings.chat_rate_limit_per_minute, 60)
    if path.startswith("/api/repos/") and path.endswith("/claim"):
        return ("repo_claim", settings.analysis_rate_limit_per_minute, 60)
    if path in ("/api/analyze/review", "/api/analyze/impact", "/api/eval/run"):
        return ("analysis", settings.analysis_rate_limit_per_minute, 60)
    return None


def _max_body_bytes_for_request(method: str, path: str) -> int:
    """Return the bounded request body ceiling for the target HTTP route."""
    if method == "POST" and path == "/api/ingest/upload":
        return max(1024, int(settings.max_upload_body_bytes))
    if method == "POST" and path == "/api/ingest/upload/batch":
        # Allow multipart form boundary overhead on top of configurable batch payload limit
        return max(1024, int(settings.upload_batch_max_bytes) + 1_048_576)
    return max(1024, int(settings.max_request_body_bytes))


async def _send_json_error(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status_code: int,
    detail: str,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class ApiProtectionMiddleware:
    """Pure ASGI middleware enforcing request size caps, optional auth, and per-IP rate limits."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])

        # Always let CORS preflight and liveness/root endpoints pass quickly
        if method == "OPTIONS" or path in ("/", "/health", "/docs", "/openapi.json", "/redoc"):
            await self.app(scope, receive, send)
            return

        # 1. Optional server-side API token guard (disabled when API_ACCESS_TOKEN is unset)
        expected_token = (settings.api_access_token or "").strip()
        if expected_token and path.startswith("/api/"):
            if not validate_api_token(headers, expected_token):
                await _send_json_error(
                    send,
                    401,
                    "Authentication required. Provide a valid X-API-Key or Bearer token.",
                )
                return

        # 2. Enforce HTTP request body size ceiling (header check + streaming byte counter)
        max_bytes = _max_body_bytes_for_request(method, path)
        raw_cl = _header_value(headers, "content-length")
        if raw_cl:
            try:
                if int(raw_cl) > max_bytes:
                    await _send_json_error(
                        send,
                        413,
                        f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
                    )
                    return
            except ValueError:
                pass

        # 3. Per-IP sliding-window rate limiting (bypassed during offline unit tests unless cleared)
        if settings.rate_limit_enabled and not os.getenv("PYTEST_CURRENT_TEST"):
            rule = _rate_limit_rule(method, path)
            if rule is not None:
                scope_name, limit, window = rule
                client_ip = extract_client_ip(
                    headers,
                    scope.get("client"),
                    trust_proxy_headers=settings.trust_proxy_headers,
                )
                allowed, retry_after = _global_rate_limiter.check(
                    scope_name, client_ip, limit, window
                )
                if not allowed:
                    await _send_json_error(
                        send,
                        429,
                        f"Rate limit exceeded for {scope_name} requests. Please retry after {retry_after} seconds.",
                        extra_headers=[(b"retry-after", str(retry_after).encode("ascii"))],
                    )
                    return

        bytes_seen = 0
        response_started = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal bytes_seen
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body") or b""
                bytes_seen += len(chunk)
                if bytes_seen > max_bytes:
                    raise _BodyTooLargeError()
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, tracking_send)
        except _BodyTooLargeError:
            if not response_started:
                await _send_json_error(
                    send,
                    413,
                    f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
                )
