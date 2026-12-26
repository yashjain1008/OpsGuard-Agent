# Multi-stage Docker build: separates build toolchain from minimal production runtime.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.12-slim AS runtime

# Principle of Least Privilege: run container as an unprivileged non-root user
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY evals ./evals

# Ensure SQLite WAL files (`*.db-wal`, `*.db-shm`) are writable by appuser
RUN mkdir -p /app/data && chown -R appuser:appgroup /app/data

# Enforce strict LangGraph checkpoint deserialization at the container environment level
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANGGRAPH_STRICT_MSGPACK=true

USER appuser
EXPOSE 8000

# For multi-replica horizontal scaling in production, swap SQLite for AsyncPostgresSaver + Redis
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]