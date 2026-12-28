# OpsGuard Agent

A stateful, multi-tenant **AI Customer Operations & Incident-Resolution Agent** built with **FastAPI**, **LangGraph**, **LangChain**, **Google Gemini**, and **SQLite (WAL)**.

OpsGuard demonstrates production AI engineering patterns: **Human-in-the-Loop (HITL)** approval gates before mutating money or orders, strict **multi-tenant isolation**, **idempotent tool execution**, **dual-mode SSE streaming**, and a **built-in lightweight Web Console**.

---

## Key Features

- **Stateful ReAct Graph (`StateGraph`)** — Cycles through `input_guardrail` → `agent_reason` → `execute_tools` / `approval_gate` / `reject_tools` / `step_limit_fallback` ([`app/agent_graph.py`](app/agent_graph.py)).
- **Human-in-the-Loop (HITL) Approvals** — Read-only tools (`lookup_order`, `search_company_policy`, `check_shipment_status`) run automatically; high-risk tools (`issue_refund`, `cancel_order`) pause via LangGraph `interrupt()` and resume only after an explicit human decision (`Command(resume=...)`).
- **Multi-Tenant Security (Confused Deputy Defense)** — `tenant_id` is never exposed to Gemini's tool schema. It is injected server-side via `RunnableConfig`, enforced in SQL (`WHERE tenant_id = ?`), and namespaced in checkpoints (`{tenant_id}:{thread_id}`).
- **Tier-0 Guardrail & Budget Bounds** — Deterministic regex guardrail blocks obvious prompt injections at 0 LLM tokens; `MAX_AGENT_STEPS`, `MAX_HISTORY_MESSAGES` (tool-pair-safe trimming), `TOOL_TIMEOUT_SECONDS`, and `THREAD_LOCK_TIMEOUT_SECONDS` bound cost and prevent runaway loops.
- **Hardened Checkpointing** — Uses `AsyncSqliteSaver` with `LANGGRAPH_STRICT_MSGPACK=true` and `JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=None)` to prevent arbitrary deserialization.
- **Idempotency & Audit Trail** — `issue_refund` and `cancel_order` record an `idempotency_key` in the same SQLite transaction as the order update, and every tool call (executed, rejected, or errored) is logged in `audit_logs`.
- **Dual-Mode SSE Streaming** — `/v1/chat/stream` uses `stream_mode=["messages", "updates"]` to stream tokens, node transitions, and `__interrupt__` events in real time.
- **Zero-Dependency Web Console** — Served directly by FastAPI at `/` ([`app/static/index.html`](app/static/index.html)) with SSE streaming, HITL approve/reject controls, telemetry, checkpoint history, and audit log viewer.

---

## Architecture Overview

```text
START
  │
  ▼
[input_guardrail] ──(blocked)──────────────────────▶ END
  │
  │ (safe)
  ▼
[agent_reason] ◄─────────────────────────────┐
  │                                          │
  ├──(no tool calls)───────────────────▶ END │
  ├──(step_count >= MAX_AGENT_STEPS)───▶ [step_limit_fallback] ──▶ END
  ├──(read-only tool)──────────────────▶ [execute_tools] ────────┘
  └──(high-risk tool)──────────────────▶ [approval_gate] (interrupt() pauses here)
                                            │
                       ┌──(approved=True)───┴───(approved=False)──┐
                       ▼                                          ▼
                [execute_tools]                            [reject_tools]
                       │                                          │
                       └──────────────────▶ [agent_reason] ◀──────┘
```

---

## Prerequisites

- **Python 3.12+** (tested with Python 3.12 / 3.13)
- **Google AI Studio API Key** ([get one here](https://aistudio.google.com/apikey))
- **Docker** *(optional, for containerized runs)*

---

## Quick Start (Local Development)

### 1. Clone the repository
```bash
git clone https://github.com/yashjain1008/OpsGuard-Agent.git
cd OpsGuard-Agent
```

### 2. Create a virtual environment & install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Generate a strong `APP_API_KEY` for protecting your API endpoints:
```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Edit `.env` and set at least the two required secrets (placeholder values fail startup validation):
```env
GEMINI_API_KEY=your_real_google_ai_studio_key
APP_API_KEY=your_generated_random_secret
```
All other settings in [`.env.example`](.env.example) have documented comments and sensible defaults.

### Configuration Reference

| Variable | Default (`config.py`) | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `APP_API_KEY` | *(required)* | Secret required in the `X-API-Key` header |
| `LANGGRAPH_STRICT_MSGPACK` | `true` (`.env.example`) | Restricts checkpoint msgpack deserialization to known-safe types |
| `GEMINI_MODEL` | `gemini-4-hydrogen` (`gemini-3.5-flash-lite` in `.env.example`) | Gemini model ID for reasoning and tool calling |
| `GEMINI_THINKING_LEVEL` | `low` | Reasoning effort for Gemini 3+/4 models (`minimal` \| `low` \| `medium` \| `high`) |
| `GEMINI_TEMPERATURE` | `0.1` | Sampling temperature (`0.0`–`1.0`) |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1536` | Max generated tokens per response (`128`–`8192`) |
| `GEMINI_TIMEOUT_SECONDS` | `35` (`65` in `.env.example`) | Per-request Gemini API timeout in seconds (`5`–`120`) |
| `OPS_DB_PATH` | `data/ops_data.db` | Operational SQLite DB (orders, policies, idempotency, audit logs) |
| `CHECKPOINT_DB_PATH` | `data/agent_checkpoints.db` | LangGraph SQLite checkpoint DB for thread memory and HITL state |
| `MAX_AGENT_STEPS` | `6` | Max LLM reasoning turns per request (`1`–`20`) |
| `MAX_HISTORY_MESSAGES` | `24` | Recent message window sent to Gemini (`4`–`100`) |
| `TOOL_TIMEOUT_SECONDS` | `10` | Per-tool execution timeout in seconds (`1`–`60`) |
| `THREAD_LOCK_TIMEOUT_SECONDS` | `5.0` | Wait limit for concurrent requests on the same `thread_id` (`0.5`–`60.0`) |
| `APP_ENV` / `LOG_LEVEL` | `development` / `INFO` | Runtime environment (`development` \| `staging` \| `production`) and log level |
| `MAX_CONCURRENT_AGENT_RUNS` | `10` | Max simultaneous agent executions (`1`–`100`) |
| `MAX_REQUEST_BODY_BYTES` | `131072` | Max HTTP request payload size in bytes |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `30` / `60` | Per-IP sliding-window rate limit |
| `ALLOWED_ORIGINS` | `["http://localhost:3000","http://127.0.0.1:3000"]` | JSON array of allowed CORS origins (only needed for a separate frontend; the built-in console is served same-origin on port `8000`) |

### 4. Start the server
```bash
uvicorn app.main:app --reload --port 8000
```

- **Web Console:** http://127.0.0.1:8000/ (paste your `APP_API_KEY` into the `X-API-Key` field in the top bar)
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs *(disabled automatically when `APP_ENV=production`)*

---

## Run with Docker

```bash
docker build -t opsguard-agent .
docker run --rm -p 8000:8000 --env-file .env -v opsguard_data:/app/data opsguard-agent
```

---

## API Endpoints

All `/v1/*` endpoints require the `X-API-Key` header matching `APP_API_KEY`.

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | No | Built-in lightweight Web Console UI |
| `GET` | `/health` | No | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/ready` | No | Readiness probe (`200 ready` / `503 starting`) |
| `POST` | `/v1/chat` | `X-API-Key` | Run a synchronous agent turn |
| `POST` | `/v1/chat/stream` | `X-API-Key` | Stream `step`, `token`, `interrupt`, `done`, and `error` SSE events |
| `POST` | `/v1/threads/{thread_id}/resume` | `X-API-Key` | Approve or reject a paused HITL action |
| `GET` | `/v1/threads/{thread_id}/state` | `X-API-Key` | Inspect current checkpoint status & pending actions |
| `GET` | `/v1/threads/{thread_id}/history` | `X-API-Key` | List historical checkpoints for time-travel debugging |
| `GET` | `/v1/audit` | `X-API-Key` | Query immutable tool audit logs for a `tenant_id` |

### Example `curl` Flow

```bash
# 1. Trigger a high-risk refund (pauses at HITL approval gate)
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $APP_API_KEY" \
  -d '{
    "thread_id": "case-101",
    "tenant_id": "acme",
    "message": "Order ORD-1001 arrived cracked. Please issue a full refund of $129.99."
  }'

# 2. Approve and resume execution
curl -X POST http://127.0.0.1:8000/v1/threads/case-101/resume \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $APP_API_KEY" \
  -d '{
    "tenant_id": "acme",
    "approved": true,
    "reviewer": "ops-lead",
    "reason": "Verified damage photo"
  }'
```

---

## Seeded Demo Data

On first boot, [`app/database.py`](app/database.py) creates `data/ops_data.db` and seeds sample data for two isolated tenants:

- **Tenant `acme`** (default):
  - `ORD-1001` — Mechanical Keyboard Pro (`$129.99`, `delivered`, 5 days ago — eligible for refund)
  - `ORD-1002` — 4K USB-C Studio Monitor (`$499.00`, `processing` — eligible for cancellation)
  - `ORD-1003` — Noise-Cancelling Headphones (`$249.50`, `shipped`, tracking `TRK-99301`)
  - `ORD-1004` — Ergonomic Laptop Stand (`$59.00`, `delivered`, 45 days ago — outside 30-day refund window)
- **Tenant `globex`** (cross-tenant isolation demo):
  - `ORD-9001` — Enterprise Server Rack (`$4,200.00`, `delivered`)

To reset the local databases back to fresh demo data:
```bash
rm -rf data/
```

---

## Testing & Evaluations

### Automated Offline Test Suite (`$0` API cost)
Uses a deterministic `ScriptedGeminiModel` against real LangGraph, real SQLite checkpoints, and FastAPI `TestClient`:
```bash
pytest -v
```

### Live Gemini Trajectory Evaluations
Runs 5 end-to-end trajectories (read-only lookup, HITL approve, HITL reject, cross-tenant isolation, Tier-0 guardrail) against your configured `GEMINI_MODEL` (requires a valid `GEMINI_API_KEY` in `.env`):
```bash
python3 -m evals.run_agent_evals
```

---

## Project Structure

```text
opsguard-agent/
├── app/
│   ├── main.py              # FastAPI app, lifespan, hardened checkpointer, HTTP routes
│   ├── agent_graph.py       # LangGraph StateGraph, nodes, routers, Tier-0 guardrail
│   ├── agent_service.py     # Thread isolation, HITL state checks, dual-mode SSE
│   ├── tools.py             # LangChain @tool definitions & RunnableConfig tenant defense
│   ├── database.py          # Async SQLite (WAL) operational DB, idempotency & audit logs
│   ├── security.py          # API key auth, rate limiter, ThreadLockManager, ASGI middlewares
│   ├── schemas.py           # Pydantic v2 request/response contracts
│   ├── config.py            # 12-factor typed settings from .env
│   ├── exceptions.py        # Domain HTTP exception hierarchy
│   ├── logging_config.py    # Structured JSON logging with PII redaction & ContextVar
│   └── static/
│       └── index.html       # Lightweight single-page Web Console
├── tests/
│   └── test_agent_api.py    # Offline FastAPI + LangGraph + SQLite test suite
├── evals/
│   └── run_agent_evals.py   # Live Gemini trajectory evaluation harness
├── .env.example             # Documented environment variable template
├── LICENSE                  # MIT License
├── requirements.txt         # Python dependencies
└── Dockerfile               # Multi-stage non-root container build
```

---

## Public Repo Safety Checklist

Before pushing to GitHub, verify [`.gitignore`](.gitignore) excludes:
- `.env` (contains your real `GEMINI_API_KEY` and `APP_API_KEY`)
- `.venv/` (virtual environment)
- `data/` (local SQLite databases)
- `__pycache__/`, `.pytest_cache/`

---

## License

This project is licensed under the [MIT License](LICENSE).
