"""
Domain Exception Hierarchy
==========================
Concept — Error Hygiene & Contract Stability:
  Never leak raw LangGraph, SQLite, or Google GenAI stack traces to API callers.
  Each domain exception maps cleanly to an HTTP status code and a stable
  machine-readable `error_code` that frontend clients can handle reliably.
"""

# Python standard library: type hints for optional structured error payloads
from typing import Any


class AIServiceError(Exception):
    """Base exception for all OpsGuard Agent errors."""

    status_code: int = 500
    error_code: str = "ai_service_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ThreadBusyError(AIServiceError):
    """Raised when another request is already mutating the same thread_id."""

    status_code = 409
    error_code = "thread_busy"


class PendingApprovalConflictError(AIServiceError):
    """Raised when a user sends a new chat message while an HITL approval is pending."""

    status_code = 409
    error_code = "thread_awaiting_approval"


class NoPendingApprovalError(AIServiceError):
    """Raised when `/resume` is called on a thread that is not paused at an interrupt."""

    status_code = 409
    error_code = "no_pending_approval"


class UpstreamRateLimitError(AIServiceError):
    """Raised when Gemini returns HTTP 429 (quota/RPM exceeded)."""

    status_code = 429
    error_code = "upstream_rate_limited"


class UpstreamTimeoutError(AIServiceError):
    """Raised when an LLM or graph invocation exceeds our configured SLA timeout."""

    status_code = 504
    error_code = "upstream_timeout"


class UpstreamUnavailableError(AIServiceError):
    """Raised when Gemini returns 5xx errors or network failures."""

    status_code = 503
    error_code = "upstream_unavailable"


class AgentExecutionError(AIServiceError):
    """Raised when an unexpected error halts graph execution."""

    status_code = 502
    error_code = "agent_execution_error"