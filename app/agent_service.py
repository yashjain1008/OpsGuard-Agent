"""
Agent Orchestration Service (Thread Scoping, HITL Conflict Checks & Dual-Mode SSE)
==================================================================================
Key Production Concepts:
  1. Scoped Thread Isolation (`f"{tenant_id}:{thread_id}"`):
     Namespaces every LangGraph checkpoint under its authenticated tenant so
     Tenant B can never hijack, inspect, or resume Tenant A's thread.
  2. HITL State-Machine Hygiene:
     - Sending a new chat message while a thread is paused at `interrupt()` raises
       `409 thread_awaiting_approval` instead of corrupting the suspended graph.
     - Calling `/resume` on a non-paused thread raises `409 no_pending_approval`.
  3. Dual-Mode Streaming (`stream_mode=["messages", "updates"]`):
     Combines token-by-token Gemini streaming (`messages`) WITH node lifecycle &
     HITL `__interrupt__` events (`updates`), solving the classic bug where
     `stream_mode="messages"` alone silently misses interrupts.
"""

# Python standard library: Semaphore for concurrency backpressure and CancelledError handling
import asyncio

# Python standard library: typing for async SSE generators and disconnect callbacks
from collections.abc import AsyncIterator, Awaitable, Callable

# Python standard library: encodes SSE `data:` frames safely so newlines never break framing
import json

# Python standard library: structured operational logging
import logging

# Python standard library: high-resolution timer for end-to-end latency and TTFT metrics
import time

# Python standard library: generic typing for LangGraph state/update payloads
from typing import Any

# LangChain Core: wraps incoming user text as a typed HumanMessage and filters streamed AIMessageChunks
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

# LangChain Core: carries thread_id, tenant_id, and recursion_limit into LangGraph execution
from langchain_core.runnables import RunnableConfig

# LangGraph: `Command(resume=...)` feeds human approval decisions back into paused `interrupt()` nodes
from langgraph.types import Command

# Local graph helpers: safe Gemini text extraction across content blocks
from app.agent_graph import extract_plain_text

# Local config: timeouts, concurrency limits, and model metadata
from app.config import Settings

# Local domain exceptions: clean 409/429/502/503/504 mappings
from app.exceptions import (
    AgentExecutionError,
    AIServiceError,
    NoPendingApprovalError,
    PendingApprovalConflictError,
    UpstreamRateLimitError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)

# Local logging: retrieves active request_id from async ContextVar
from app.logging_config import request_id_ctx

# Local schemas: typed API response envelopes
from app.schemas import (
    AgentTelemetry,
    AgentTurnResponse,
    ApprovalDecisionRequest,
    ChatRequest,
    CheckpointHistoryItem,
    PendingAction,
    ThreadHistoryResponse,
    ThreadStateResponse,
)

# Local security: per-thread lock manager preventing concurrent checkpoint corruption
from app.security import ThreadLockManager

logger = logging.getLogger(__name__)


def _scope_thread_id(tenant_id: str, thread_id: str) -> str:
    """Namespaces LangGraph threads by tenant to enforce strict cross-tenant isolation."""
    return f"{tenant_id}:{thread_id}"


def _extract_pending_interrupt(state_snapshot: Any) -> tuple[str | None, list[PendingAction]]:
    """Extracts approval prompt and pending high-risk actions from a paused LangGraph snapshot."""
    interrupts = getattr(state_snapshot, "interrupts", None) or ()
    if not interrupts:
        return None, []

    first_val = getattr(interrupts[0], "value", None)
    if not isinstance(first_val, dict):
        return "Action requires human approval.", []

    prompt = str(first_val.get("approval_prompt", "Action requires human approval."))
    raw_actions = first_val.get("pending_actions", [])
    actions = [PendingAction(**item) for item in raw_actions if isinstance(item, dict)]
    return prompt, actions


def _extract_last_ai_reply(messages: list[Any]) -> str | None:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = extract_plain_text(msg).strip()
            if text:
                return text
    return None


def _collect_turn_tools(messages: list[Any], start_index: int) -> list[str]:
    """Lists tool names executed since `start_index` (current turn only)."""
    invoked: list[str] = []
    for msg in messages[start_index:]:
        if isinstance(msg, ToolMessage) and msg.name:
            invoked.append(msg.name)
    return invoked


def _map_execution_error(exc: Exception) -> AIServiceError:
    """Maps Google/LangChain/network errors cleanly into domain HTTP exceptions."""
    if isinstance(exc, AIServiceError):
        return exc
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return UpstreamTimeoutError("Agent execution timed out. Please retry.")

    err_name = type(exc).__name__.lower()
    err_text = str(exc).lower()
    if "ratelimit" in err_name or "429" in err_text or "resourceexhausted" in err_text:
        return UpstreamRateLimitError("Gemini rate limit exceeded. Please retry shortly.")
    if any(code in err_text for code in ("500", "502", "503", "504", "unavailable", "connection")):
        return UpstreamUnavailableError("Gemini service is temporarily unavailable.")

    logger.exception("Agent graph execution failed", exc_info=exc)
    return AgentExecutionError("Agent failed to complete the request safely.")


class OpsAgentService:
    """High-level orchestration wrapper around the compiled LangGraph agent."""

    def __init__(
        self,
        *,
        graph: Any,
        settings: Settings,
        thread_locks: ThreadLockManager,
    ) -> None:
        self._graph = graph
        self._settings = settings
        self._thread_locks = thread_locks
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_agent_runs)

    def _build_config(self, tenant_id: str, thread_id: str) -> RunnableConfig:
        return {
            "configurable": {
                "thread_id": _scope_thread_id(tenant_id, thread_id),
                "tenant_id": tenant_id,
                "display_thread_id": thread_id,
            },
            "recursion_limit": self._settings.langgraph_recursion_limit,
        }

    async def chat(self, payload: ChatRequest) -> AgentTurnResponse:
        """Executes one conversational turn (or pauses cleanly at an HITL approval gate)."""
        started_at = time.perf_counter()
        scoped_id = _scope_thread_id(payload.tenant_id, payload.thread_id)
        config = self._build_config(payload.tenant_id, payload.thread_id)

        async with self._thread_locks.acquire(scoped_id):
            existing_state = await self._graph.aget_state(config)
            approval_prompt, pending_actions = _extract_pending_interrupt(existing_state)
            if pending_actions:
                raise PendingApprovalConflictError(
                    "This thread is paused awaiting human approval. Call /resume first.",
                    details={
                        "approval_prompt": approval_prompt,
                        "pending_actions": [a.model_dump() for a in pending_actions],
                    },
                )

            prior_values = getattr(existing_state, "values", None) or {}
            prior_msg_count = len(prior_values.get("messages", []))
            prior_in = int(prior_values.get("total_input_tokens", 0) or 0)
            prior_out = int(prior_values.get("total_output_tokens", 0) or 0)
            prior_think = int(prior_values.get("total_thinking_tokens", 0) or 0)

            graph_input = {
                "messages": [HumanMessage(content=payload.message)],
                "step_count": 0,  # Reset per-turn step budget while keeping message memory
            }

            async with self._semaphore:
                try:
                    await self._graph.ainvoke(graph_input, config=config)
                except Exception as exc:
                    raise _map_execution_error(exc) from exc

            return await self._format_turn_response(
                config=config,
                tenant_id=payload.tenant_id,
                thread_id=payload.thread_id,
                started_at=started_at,
                prior_msg_count=prior_msg_count,
                prior_tokens=(prior_in, prior_out, prior_think),
            )

    async def resume(
        self, thread_id: str, decision: ApprovalDecisionRequest
    ) -> AgentTurnResponse:
        """Resumes a paused HITL thread using LangGraph `Command(resume=...)`."""
        started_at = time.perf_counter()
        scoped_id = _scope_thread_id(decision.tenant_id, thread_id)
        config = self._build_config(decision.tenant_id, thread_id)

        async with self._thread_locks.acquire(scoped_id):
            existing_state = await self._graph.aget_state(config)
            _, pending_actions = _extract_pending_interrupt(existing_state)
            if not pending_actions:
                raise NoPendingApprovalError(
                    f"Thread '{thread_id}' has no pending approval to resume."
                )

            prior_values = getattr(existing_state, "values", None) or {}
            prior_msg_count = len(prior_values.get("messages", []))
            prior_in = int(prior_values.get("total_input_tokens", 0) or 0)
            prior_out = int(prior_values.get("total_output_tokens", 0) or 0)
            prior_think = int(prior_values.get("total_thinking_tokens", 0) or 0)

            resume_cmd = Command(
                resume={
                    "approved": decision.approved,
                    "reviewer": decision.reviewer,
                    "reason": decision.reason,
                }
            )

            async with self._semaphore:
                try:
                    await self._graph.ainvoke(resume_cmd, config=config)
                except Exception as exc:
                    raise _map_execution_error(exc) from exc

            return await self._format_turn_response(
                config=config,
                tenant_id=decision.tenant_id,
                thread_id=thread_id,
                started_at=started_at,
                prior_msg_count=prior_msg_count,
                prior_tokens=(prior_in, prior_out, prior_think),
            )

    async def _format_turn_response(
        self,
        *,
        config: RunnableConfig,
        tenant_id: str,
        thread_id: str,
        started_at: float,
        prior_msg_count: int,
        prior_tokens: tuple[int, int, int],
    ) -> AgentTurnResponse:
        final_state = await self._graph.aget_state(config)
        values = getattr(final_state, "values", None) or {}
        messages = values.get("messages", [])
        approval_prompt, pending_actions = _extract_pending_interrupt(final_state)

        in_delta = max(0, int(values.get("total_input_tokens", 0) or 0) - prior_tokens[0])
        out_delta = max(0, int(values.get("total_output_tokens", 0) or 0) - prior_tokens[1])
        think_delta = max(0, int(values.get("total_thinking_tokens", 0) or 0) - prior_tokens[2])

        telemetry = AgentTelemetry(
            steps_executed=int(values.get("step_count", 0) or 0),
            tools_invoked=_collect_turn_tools(messages, prior_msg_count),
            input_tokens=in_delta,
            output_tokens=out_delta,
            thinking_tokens=think_delta,
            latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
        )

        if values.get("blocked"):
            status_val = "blocked"
            reply = _extract_last_ai_reply(messages)
        elif pending_actions:
            status_val = "awaiting_approval"
            reply = None
        else:
            status_val = "completed"
            reply = _extract_last_ai_reply(messages)

        logger.info(
            "Completed agent turn",
            extra={
                "tenant_id": tenant_id,
                "thread_id": thread_id,
                "status": status_val,
                "steps": telemetry.steps_executed,
                "tools": telemetry.tools_invoked,
                "latency_ms": telemetry.latency_ms,
            },
        )
        return AgentTurnResponse(
            request_id=request_id_ctx.get(),
            thread_id=thread_id,
            tenant_id=tenant_id,
            model=self._settings.gemini_model,
            status=status_val,
            reply=reply,
            pending_actions=pending_actions,
            approval_prompt=approval_prompt,
            telemetry=telemetry,
        )

    async def chat_stream(
        self,
        payload: ChatRequest,
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[str]:
        """
        Real-time dual-mode SSE streaming (`stream_mode=["messages", "updates"]`):
          - `event: step`      -> emitted as graph nodes complete (reasoning, tool execution)
          - `event: token`     -> emitted token-by-token as Gemini generates prose
          - `event: interrupt` -> emitted when HITL pauses for human approval
          - `event: done`      -> final status, TTFT, and latency summary
          - `event: error`     -> structured error event on conflict/upstream failure
        """
        started_at = time.perf_counter()
        ttft_ms: float | None = None
        scoped_id = _scope_thread_id(payload.tenant_id, payload.thread_id)
        config = self._build_config(payload.tenant_id, payload.thread_id)

        try:
            async with self._thread_locks.acquire(scoped_id):
                existing_state = await self._graph.aget_state(config)
                approval_prompt, pending_actions = _extract_pending_interrupt(existing_state)
                if pending_actions:
                    err_payload = {
                        "error_code": "thread_awaiting_approval",
                        "message": "This thread is paused awaiting human approval. Call /resume first.",
                        "approval_prompt": approval_prompt,
                        "pending_actions": [a.model_dump() for a in pending_actions],
                    }
                    yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
                    return

                graph_input = {
                    "messages": [HumanMessage(content=payload.message)],
                    "step_count": 0,
                }

                async with self._semaphore:
                    async for mode, chunk in self._graph.astream(
                        graph_input,
                        config=config,
                        stream_mode=["messages", "updates"],
                    ):
                        if await is_disconnected():
                            logger.info("Client disconnected during agent SSE stream")
                            return

                        if mode == "messages":
                            msg_chunk, metadata = chunk
                            # Stream only tokens produced by the reasoning LLM node
                            if (
                                isinstance(msg_chunk, AIMessageChunk)
                                and metadata.get("langgraph_node") == "agent_reason"
                            ):
                                text = extract_plain_text(msg_chunk)
                                if text:
                                    if ttft_ms is None:
                                        ttft_ms = round((time.perf_counter() - started_at) * 1000, 2)
                                    yield f"event: token\ndata: {json.dumps({'text': text})}\n\n"

                        elif mode == "updates" and isinstance(chunk, dict):
                            if "__interrupt__" in chunk:
                                intr = chunk["__interrupt__"][0]
                                val = getattr(intr, "value", intr)
                                yield f"event: interrupt\ndata: {json.dumps(val, default=str)}\n\n"
                            else:
                                for node_name in chunk.keys():
                                    yield f"event: step\ndata: {json.dumps({'node': node_name})}\n\n"

                final_state = await self._graph.aget_state(config)
                values = getattr(final_state, "values", None) or {}
                _, final_pending = _extract_pending_interrupt(final_state)
                final_status = (
                    "blocked"
                    if values.get("blocked")
                    else ("awaiting_approval" if final_pending else "completed")
                )
                done_payload = {
                    "request_id": request_id_ctx.get(),
                    "thread_id": payload.thread_id,
                    "status": final_status,
                    "ttft_ms": ttft_ms,
                    "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                }
                yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            mapped = _map_execution_error(exc)
            err = {"error_code": mapped.error_code, "message": mapped.message}
            yield f"event: error\ndata: {json.dumps(err)}\n\n"

    async def get_thread_state(self, tenant_id: str, thread_id: str) -> ThreadStateResponse:
        config = self._build_config(tenant_id, thread_id)
        snapshot = await self._graph.aget_state(config)
        values = getattr(snapshot, "values", None) or {}
        messages = values.get("messages", [])
        _, pending = _extract_pending_interrupt(snapshot)

        if not messages:
            state_status = "idle"
        elif values.get("blocked"):
            state_status = "blocked"
        elif pending:
            state_status = "awaiting_approval"
        else:
            state_status = "completed"

        return ThreadStateResponse(
            thread_id=thread_id,
            tenant_id=tenant_id,
            status=state_status,
            step_count=int(values.get("step_count", 0) or 0),
            message_count=len(messages),
            pending_actions=pending,
            last_reply=_extract_last_ai_reply(messages),
        )

    async def get_thread_history(
        self, tenant_id: str, thread_id: str, limit: int = 15
    ) -> ThreadHistoryResponse:
        """Exposes LangGraph's built-in checkpoint history for Time-Travel debugging."""
        config = self._build_config(tenant_id, thread_id)
        items: list[CheckpointHistoryItem] = []

        async for snap in self._graph.aget_state_history(config, limit=limit):
            values = getattr(snap, "values", None) or {}
            cp_id = str(snap.config.get("configurable", {}).get("checkpoint_id", ""))
            items.append(
                CheckpointHistoryItem(
                    checkpoint_id=cp_id,
                    step_count=int(values.get("step_count", 0) or 0),
                    message_count=len(values.get("messages", [])),
                    next_nodes=list(getattr(snap, "next", ()) or ()),
                )
            )

        return ThreadHistoryResponse(
            thread_id=thread_id,
            tenant_id=tenant_id,
            checkpoints=items,
        )