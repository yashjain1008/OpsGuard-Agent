"""
FastAPI Entry Point, Lifespan Checkpointer Security & Routes
============================================================
Security Highlight — Strict Msgpack Deserialization:
  We BOTH set `LANGGRAPH_STRICT_MSGPACK=true` BEFORE importing LangGraph's
  checkpointer AND explicitly pass `JsonPlusSerializer(pickle_fallback=False,
  allowed_msgpack_modules=None)` to `AsyncSqliteSaver`. This defends against
  arbitrary code execution if the checkpoint database is ever tampered with,
  and is immune to Python module import-order bugs.
"""

# Python standard library: OS env access used to enforce strict msgpack BEFORE checkpointer import
import os

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

# Python standard library: async iterator typing for FastAPI's lifespan startup/shutdown hook
from collections.abc import AsyncIterator

# Python standard library: decorator turning an async generator into a lifespan context manager
from contextlib import asynccontextmanager

# Python standard library: structured operational logging
import logging

# Python standard library: creates parent directories for SQLite checkpoint files cleanly
from pathlib import Path

# aiosqlite: async SQLite connection passed into LangGraph's AsyncSqliteSaver with WAL pragmas
import aiosqlite

# FastAPI: async web framework, dependency injection, query validation, and SSE streaming
from fastapi import Depends, FastAPI, Query, Request, status

# FastAPI: catches Pydantic request validation errors to return our uniform ErrorResponse
from fastapi.exceptions import RequestValidationError

# FastAPI: CORS middleware controlling allowed browser origins
from fastapi.middleware.cors import CORSMiddleware

# FastAPI: JSON, File, and Server-Sent Events streaming response classes
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

# LangGraph Checkpointing: hardened serializer preventing arbitrary object deserialization (RCE defense)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# LangGraph SQLite Checkpointer: persists durable graph state & HITL interrupts asynchronously
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# Local graph builder: compiles StateGraph and constructs the Gemini ChatGoogleGenerativeAI model
from app.agent_graph import build_agent_graph, build_gemini_chat_model

# Local agent service: coordinates thread locking, HITL state checks, and dual-mode SSE
from app.agent_service import OpsAgentService

# Local config: 12-factor typed settings
from app.config import Settings, get_settings

# Local operational DB: orders, policies, idempotency ledger, and audit logs
from app.database import OpsDatabase

# Local exceptions: clean domain error base class
from app.exceptions import AIServiceError

# Local logging: JSON formatter + ContextVar correlation IDs
from app.logging_config import configure_logging, request_id_ctx

# Local schemas: typed API request/response contracts
from app.schemas import (
    TENANT_PATTERN,
    THREAD_PATTERN,
    AgentTurnResponse,
    ApprovalDecisionRequest,
    AuditLogRecord,
    AuditLogResponse,
    ChatRequest,
    ErrorResponse,
    ThreadHistoryResponse,
    ThreadStateResponse,
)

# Local security: API key auth, rate limiter, thread lock manager, and pure-ASGI middlewares
from app.security import (
    InMemoryRateLimiter,
    RequestSizeLimitMiddleware,
    SecurityAndRequestIDMiddleware,
    ThreadLockManager,
    enforce_rate_limit,
    verify_api_key,
)

# Local tools: LangChain @tool registry bound to OpsDatabase
from app.tools import build_ops_tools

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initializes DBs, hardened SQLite checkpointer, and compiled LangGraph agent."""
    settings = get_settings()
    configure_logging(settings.log_level)

    # 1. Operational SQLite DB (WAL mode)
    ops_db = OpsDatabase(settings.ops_db_path)
    await ops_db.init()

    # 2. LangGraph AsyncSqliteSaver with WAL + strict msgpack serializer
    if settings.checkpoint_db_path != ":memory:":
        Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
    cp_conn = await aiosqlite.connect(settings.checkpoint_db_path)
    await cp_conn.execute("PRAGMA journal_mode = WAL;")
    await cp_conn.execute("PRAGMA synchronous = NORMAL;")
    await cp_conn.execute("PRAGMA busy_timeout = 5000;")

    strict_serde = JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=None)
    checkpointer = AsyncSqliteSaver(conn=cp_conn, serde=strict_serde)
    await checkpointer.setup()

    # 3. Allow injecting a custom LLM in tests via `app.state.custom_llm`
    llm = getattr(app.state, "custom_llm", None) or build_gemini_chat_model(settings)
    tools, tool_map = build_ops_tools(ops_db)
    graph = build_agent_graph(
        llm=llm,
        tools=tools,
        tool_map=tool_map,
        db=ops_db,
        settings=settings,
        checkpointer=checkpointer,
    )

    thread_locks = ThreadLockManager(timeout_seconds=settings.thread_lock_timeout_seconds)
    app.state.settings = settings
    app.state.ops_db = ops_db
    app.state.graph = graph
    app.state.agent_service = OpsAgentService(
        graph=graph, settings=settings, thread_locks=thread_locks
    )
    app.state.rate_limiter = InMemoryRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    logger.info(
        "OpsGuard Agent started",
        extra={
            "env": settings.app_env,
            "model": settings.gemini_model,
            "thinking_level": settings.gemini_thinking_level,
        },
    )
    try:
        yield
    finally:
        await cp_conn.close()
        await ops_db.close()
        logger.info("OpsGuard Agent shut down cleanly")


def get_agent_service(request: Request) -> OpsAgentService:
    return request.app.state.agent_service


def get_ops_db(request: Request) -> OpsDatabase:
    return request.app.state.ops_db


def create_app(custom_llm: object | None = None) -> FastAPI:
    """Application factory enabling zero-cost offline testing with scripted LLMs."""
    settings = get_settings()
    docs_url = None if settings.app_env == "production" else "/docs"
    redoc_url = None if settings.app_env == "production" else "/redoc"

    app = FastAPI(
        title="OpsGuard Agent",
        version="1.0.0",
        description="Production Stateful LangGraph + LangChain + Gemini Agent with HITL Approvals.",
        lifespan=lifespan,
        docs_url=docs_url,
        redoc_url=redoc_url,
    )
    if custom_llm is not None:
        app.state.custom_llm = custom_llm

    # Middleware stack (last added runs FIRST on incoming HTTP requests)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.max_request_body_bytes)
    app.add_middleware(SecurityAndRequestIDMiddleware)

    # --- Global Exception Handlers ---
    @app.exception_handler(AIServiceError)
    async def handle_ai_error(_: Request, exc: AIServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code=exc.error_code,
                message=exc.message,
                request_id=request_id_ctx.get(),
                details=exc.details,
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {"msg": "Invalid request payload."}
        loc = ".".join(str(p) for p in first_err.get("loc", []))
        detail = f"{loc}: {first_err.get('msg')}" if loc else str(first_err.get("msg"))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error_code="validation_error",
                message=detail,
                request_id=request_id_ctx.get(),
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="internal_server_error",
                message="An unexpected internal error occurred.",
                request_id=request_id_ctx.get(),
            ).model_dump(),
        )

    # --- Lightweight Web Console (Zero-Dependency Single-Page UI) ---
    _ui_index_path = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def web_console() -> FileResponse:
        return FileResponse(_ui_index_path, media_type="text/html; charset=utf-8")

    # --- Health Probes (Unauthenticated for Cloud Load Balancers) ---
    @app.get("/health", tags=["System"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["System"])
    async def readiness(request: Request) -> JSONResponse:
        ready = hasattr(request.app.state, "agent_service") and hasattr(request.app.state, "ops_db")
        code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content={"status": "ready" if ready else "starting"})

    # --- Agent Execution & HITL Endpoints ---
    @app.post(
        "/v1/chat",
        response_model=AgentTurnResponse,
        tags=["Agent"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def chat_turn(
        payload: ChatRequest,
        service: OpsAgentService = Depends(get_agent_service),
    ) -> AgentTurnResponse:
        """Runs a stateful agent turn; returns `completed`, `awaiting_approval`, or `blocked`."""
        return await service.chat(payload)

    @app.post(
        "/v1/chat/stream",
        tags=["Agent"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def chat_turn_stream(
        payload: ChatRequest,
        request: Request,
        service: OpsAgentService = Depends(get_agent_service),
    ) -> StreamingResponse:
        """Streams tokens, node steps, and HITL interrupt events via Server-Sent Events (SSE)."""
        return StreamingResponse(
            service.chat_stream(payload, is_disconnected=request.is_disconnected),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post(
        "/v1/threads/{thread_id}/resume",
        response_model=AgentTurnResponse,
        tags=["Human-in-the-Loop"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def resume_paused_thread(
        thread_id: str,
        decision: ApprovalDecisionRequest,
        service: OpsAgentService = Depends(get_agent_service),
    ) -> AgentTurnResponse:
        """Approves or rejects paused high-risk tool actions and resumes the LangGraph thread."""
        return await service.resume(thread_id, decision)

    @app.get(
        "/v1/threads/{thread_id}/state",
        response_model=ThreadStateResponse,
        tags=["Observability"],
        dependencies=[Depends(verify_api_key)],
    )
    async def inspect_thread_state(
        thread_id: str,
        tenant_id: str = Query(default="acme", pattern=TENANT_PATTERN),
        service: OpsAgentService = Depends(get_agent_service),
    ) -> ThreadStateResponse:
        """Inspects current checkpoint state and any pending human approvals."""
        return await service.get_thread_state(tenant_id, thread_id)

    @app.get(
        "/v1/threads/{thread_id}/history",
        response_model=ThreadHistoryResponse,
        tags=["Observability"],
        dependencies=[Depends(verify_api_key)],
    )
    async def inspect_thread_history(
        thread_id: str,
        tenant_id: str = Query(default="acme", pattern=TENANT_PATTERN),
        limit: int = Query(default=15, ge=1, le=50),
        service: OpsAgentService = Depends(get_agent_service),
    ) -> ThreadHistoryResponse:
        """Lists historical LangGraph checkpoints for time-travel auditing and debugging."""
        return await service.get_thread_history(tenant_id, thread_id, limit=limit)

    @app.get(
        "/v1/audit",
        response_model=AuditLogResponse,
        tags=["Observability"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_tool_audit_logs(
        tenant_id: str = Query(default="acme", pattern=TENANT_PATTERN),
        limit: int = Query(default=30, ge=1, le=100),
        db: OpsDatabase = Depends(get_ops_db),
    ) -> AuditLogResponse:
        """Returns immutable tool execution & approval audit logs scoped to `tenant_id`."""
        rows = await db.list_audit_logs(tenant_id, limit=limit)
        return AuditLogResponse(
            tenant_id=tenant_id,
            records=[AuditLogRecord(**r) for r in rows],
        )

    return app


app = create_app()