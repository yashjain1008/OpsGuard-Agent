"""
API Security, Rate Limiting, Per-Thread Locking & Pure-ASGI Middlewares
=======================================================================
Key Production Concepts:
  1. Pure ASGI Middlewares vs Starlette `BaseHTTPMiddleware`:
     `BaseHTTPMiddleware` buffers streaming responses and breaks SSE. Pure ASGI
     middlewares wrap `(scope, receive, send)` directly for maximum speed and
     zero SSE interference.
  2. `ThreadLockManager` (Concurrency Control):
     If two HTTP requests hit the same `thread_id` concurrently, LangGraph's
     checkpointer can suffer lost updates or duplicate tool executions. A
     per-thread `asyncio.Lock` with a short timeout prevents race conditions cleanly.
"""

# Python standard library: async primitives (Lock, wait_for, TimeoutError) for non-blocking concurrency
import asyncio

# Python standard library: double-ended queue (O(1) pops) for sliding-window rate limiting
from collections import deque

# Python standard library: decorator for writing clean `async with` context managers
from contextlib import asynccontextmanager

# Python standard library: constant-time string comparison (`compare_digest`) preventing timing attacks
import hmac

# Python standard library: encodes JSON error responses inside pure-ASGI middlewares
import json

# Python standard library: validates caller-supplied X-Request-ID against log injection
import re

# Python standard library: monotonic clock (unaffected by OS wall-clock jumps) for rate-limit windows
import time

# Python standard library: generates random correlation IDs when caller omits X-Request-ID
import uuid

# Python standard library: async iterator typing for context managers
from collections.abc import AsyncIterator

# FastAPI: dependency injection helpers, HTTP headers, and status codes
from fastapi import Depends, Header, HTTPException, Request, status

# Starlette (powers FastAPI): low-level ASGI interface types for zero-overhead middlewares
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Local config module: loads typed API keys and limits
from app.config import Settings, get_settings

# Local domain exceptions: raises clean 409 Conflict when a thread is currently locked
from app.exceptions import ThreadBusyError

# Local logging module: binds per-request correlation IDs into async ContextVar
from app.logging_config import request_id_ctx

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{1,64}$")


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Validates `X-API-Key` using constant-time comparison to defeat timing side-channels."""
    expected = settings.app_api_key.get_secret_value()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


class InMemoryRateLimiter:
    """
    Sliding-window rate limiter with bounded memory (evicts oldest IP buckets to prevent OOM).
    Scalability upgrade path: swap with Redis (`INCR`/`ZREMRANGEBYSCORE`) across multi-worker pods.
    """

    def __init__(
        self, max_requests: int, window_seconds: int, max_tracked_ips: int = 10_000
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._max_tracked_ips = max_tracked_ips
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self._window_seconds

        async with self._lock:
            if client_key not in self._buckets and len(self._buckets) >= self._max_tracked_ips:
                del self._buckets[next(iter(self._buckets))]

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0


async def enforce_rate_limit(request: Request) -> None:
    limiter: InMemoryRateLimiter = request.app.state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = await limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Retry later.",
            headers={"Retry-After": str(retry_after)},
        )


class ThreadLockManager:
    """
    Serializes concurrent requests targeting the same `(tenant_id, thread_id)`.
    - Prevents checkpoint race conditions when a user double-clicks "Send" or "Approve".
    - Evicts idle unlocked entries when `max_locks` is reached to keep memory bounded.
    - For multi-replica clusters, replace with a Redis distributed lock (Redlock / SET NX PX).
    """

    def __init__(self, timeout_seconds: float = 5.0, max_locks: int = 5000) -> None:
        self._timeout = timeout_seconds
        self._max_locks = max_locks
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    @asynccontextmanager
    async def acquire(self, scoped_thread_id: str) -> AsyncIterator[None]:
        async with self._guard:
            if scoped_thread_id not in self._locks and len(self._locks) >= self._max_locks:
                # Evict unlocked entries only so we never drop an active lock
                idle_keys = [k for k, lk in self._locks.items() if not lk.locked()]
                for k in idle_keys[: max(1, len(idle_keys) // 2)]:
                    del self._locks[k]
            lock = self._locks.setdefault(scoped_thread_id, asyncio.Lock())

        try:
            await asyncio.wait_for(lock.acquire(), timeout=self._timeout)
        except TimeoutError as exc:
            raise ThreadBusyError(
                "Another request is already running for this thread_id. Retry shortly."
            ) from exc

        try:
            yield
        finally:
            lock.release()


class _PayloadTooLargeError(Exception):
    """Internal control-flow signal raised when streamed body exceeds max_bytes."""


class RequestSizeLimitMiddleware:
    """Pure-ASGI body-size guard stopping both declared Content-Length and chunked DoS."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, val in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    if int(val.decode("ascii")) > self.max_bytes:
                        await self._send_json(
                            send,
                            413,
                            "payload_too_large",
                            f"Request body exceeds limit of {self.max_bytes} bytes.",
                        )
                        return
                except ValueError:
                    await self._send_json(
                        send, 400, "invalid_content_length", "Invalid Content-Length header."
                    )
                    return

        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > self.max_bytes:
                    raise _PayloadTooLargeError()
            return msg

        async def tracked_send(msg: Message) -> None:
            nonlocal started
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _PayloadTooLargeError:
            if not started:
                await self._send_json(
                    send,
                    413,
                    "payload_too_large",
                    f"Request body exceeds limit of {self.max_bytes} bytes.",
                )

    async def _send_json(
        self, send: Send, status_code: int, error_code: str, message: str
    ) -> None:
        body = json.dumps(
            {
                "error_code": error_code,
                "message": message,
                "request_id": request_id_ctx.get(),
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class SecurityAndRequestIDMiddleware:
    """Assigns sanitized `X-Request-ID` in `ContextVar` and attaches HTTP security headers."""

    _SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
        (b"cache-control", b"no-store"),
    ]

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming_id = ""
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-request-id":
                candidate = v.decode("latin-1", errors="ignore").strip()
                if _SAFE_REQ_ID_RE.match(candidate):
                    incoming_id = candidate
                break

        req_id = incoming_id or uuid.uuid4().hex
        token = request_id_ctx.set(req_id)

        async def send_with_headers(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                headers = list(msg.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                headers.append((b"x-request-id", req_id.encode("ascii")))
                for h_name, h_val in self._SECURITY_HEADERS:
                    if h_name not in existing:
                        headers.append((h_name, h_val))
                msg = {**msg, "headers": headers}
            await send(msg)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            request_id_ctx.reset(token)