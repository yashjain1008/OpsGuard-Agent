"""
Structured JSON Logging, Async Request Correlation & PII Scrubbing
==================================================================
Concepts:
  1. `ContextVar`: Async Python runs hundreds of coroutines on one OS thread.
     A `ContextVar` gives each HTTP request its own isolated `request_id` without
     passing it through every single function signature.
  2. PII Redaction: Scrubs emails, payment card numbers, and phone numbers BEFORE
     logs ever leave the process (critical for SOC2/GDPR/DPDP compliance).
"""

# Python standard library: async-safe per-task context storage for request correlation IDs
from contextvars import ContextVar

# Python standard library: UTC timestamps in ISO-8601 format for structured logs
from datetime import datetime, timezone

# Python standard library: serializes structured log dictionaries into single-line JSON
import json

# Python standard library: standard logging framework extended with our custom JsonFormatter
import logging

# Python standard library: compiled regular expressions for fast PII pattern redaction
import re

# Python standard library: generic type hint for structured log payloads
from typing import Any

# Stores the active HTTP request's correlation ID across awaited coroutines
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-()]{8,16}\d)(?!\d)")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def redact_pii(text: str) -> str:
    """Masks emails, card numbers, and phone numbers before writing logs."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _CARD_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


class JsonFormatter(logging.Formatter):
    """Formats every log record as single-line JSON for Datadog/CloudWatch/GCP Logging."""

    _RESERVED = {
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module", "msecs",
        "message", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "thread", "threadName", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": redact_pii(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configures root logger once at startup and quiets noisy HTTP/DB libraries."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)

    for noisy in ("httpx", "httpcore", "aiosqlite", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)