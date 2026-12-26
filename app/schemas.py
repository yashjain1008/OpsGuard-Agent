"""
API Data Contracts (Pydantic v2)
================================
Concept — Strict Schema Boundaries:
  Using `ConfigDict(extra="forbid")` rejects unexpected fields immediately (422),
  and allowlist regexes on `tenant_id` and `thread_id` prevent path/key injection
  into our checkpointer and SQLite tables.
"""

# Python standard library: regexes for stripping hidden control characters from user input
import re

# Python standard library: strict literal enums and flexible dict typing
from typing import Any, Literal

# Pydantic v2: high-speed Rust-backed JSON validation and OpenAPI schema generation
from pydantic import BaseModel, ConfigDict, Field, field_validator

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TENANT_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
THREAD_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


def _sanitize_text(value: str) -> str:
    return _CONTROL_CHARS_RE.sub("", value).strip()


class ChatRequest(BaseModel):
    """Input payload for `POST /v1/chat` and `POST /v1/chat/stream`."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(
        ...,
        pattern=THREAD_PATTERN,
        description="Conversation session ID persisted by LangGraph's checkpointer.",
        examples=["support-case-101"],
    )
    tenant_id: str = Field(
        default="acme",
        pattern=TENANT_PATTERN,
        description="Authenticated tenant boundary (never controllable by the LLM).",
        examples=["acme"],
    )
    message: str = Field(
        ...,
        min_length=2,
        max_length=4000,
        description="Customer or operator message for the agent.",
        examples=["Please check order ORD-1001 and refund it because the item arrived cracked."],
    )

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        cleaned = _sanitize_text(value)
        if len(cleaned) < 2:
            raise ValueError("message must contain at least 2 printable characters.")
        return cleaned


class ApprovalDecisionRequest(BaseModel):
    """Input payload for `POST /v1/threads/{thread_id}/resume` (Human-in-the-Loop)."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(default="acme", pattern=TENANT_PATTERN)
    approved: bool = Field(
        ...,
        description="True to execute the paused high-risk tool(s); False to reject cleanly.",
    )
    reviewer: str = Field(
        ...,
        min_length=2,
        max_length=80,
        description="Identity of the human operator approving or rejecting the action.",
        examples=["ops-lead-yash"],
    )
    reason: str = Field(
        default="",
        max_length=500,
        description="Optional audit note explaining why the action was approved or rejected.",
        examples=["Verified damage photos attached to ticket."],
    )

    @field_validator("reviewer", "reason")
    @classmethod
    def clean_fields(cls, value: str) -> str:
        return _sanitize_text(value)


class PendingAction(BaseModel):
    """Structured representation of a paused high-risk tool awaiting human approval."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    risk_level: Literal["read_only", "high_risk"]


class AgentTelemetry(BaseModel):
    """End-to-end observability metrics for every agent turn."""

    steps_executed: int = Field(default=0, ge=0)
    tools_invoked: list[str] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(..., ge=0.0)


class AgentTurnResponse(BaseModel):
    """Standard envelope returned by `/v1/chat` and `/v1/threads/{thread_id}/resume`."""

    request_id: str
    thread_id: str
    tenant_id: str
    model: str
    status: Literal["completed", "awaiting_approval", "blocked"]
    reply: str | None = None
    pending_actions: list[PendingAction] = Field(default_factory=list)
    approval_prompt: str | None = None
    telemetry: AgentTelemetry


class ThreadStateResponse(BaseModel):
    """Current checkpoint snapshot for `GET /v1/threads/{thread_id}/state`."""

    thread_id: str
    tenant_id: str
    status: Literal["idle", "awaiting_approval", "completed", "blocked"]
    step_count: int
    message_count: int
    pending_actions: list[PendingAction] = Field(default_factory=list)
    last_reply: str | None = None


class CheckpointHistoryItem(BaseModel):
    """Single historical superstep snapshot (LangGraph Time-Travel debugging)."""

    checkpoint_id: str
    step_count: int
    message_count: int
    next_nodes: list[str]


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    tenant_id: str
    checkpoints: list[CheckpointHistoryItem]


class AuditLogRecord(BaseModel):
    id: int
    created_at: str
    tenant_id: str
    thread_id: str
    tool_name: str
    tool_call_id: str
    status: str
    approved_by: str | None = None
    args_json: str
    result_preview: str


class AuditLogResponse(BaseModel):
    tenant_id: str
    records: list[AuditLogRecord]


class ErrorResponse(BaseModel):
    """Consistent error envelope returned across all 4xx/5xx endpoints."""

    error_code: str
    message: str
    request_id: str
    details: dict[str, Any] | None = None