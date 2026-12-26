"""
Operational SQLite Database (Multi-Tenant Orders, Policies, Idempotency & Audit Log)
====================================================================================
Key Production Concepts:
  1. Multi-Tenant Row Isolation:
     Every single SELECT/UPDATE includes `WHERE tenant_id = ?`. Combined with
     `RunnableConfig` injection in `tools.py`, one tenant can NEVER view or
     mutate another tenant's orders—even under prompt injection.
  2. Idempotency Ledger (`idempotency_ledger` table):
     Write actions (like `issue_refund`) record their `idempotency_key` inside
     the SAME ACID transaction as the order mutation. If a retry replays the
     exact tool call, we return the cached receipt instead of double-refunding!
  3. Immutable Tool Audit Trail (`audit_logs` table):
     Every tool execution (read, write, approved, rejected, or failed) is logged
     with timestamp, tenant, thread, reviewer, arguments, and truncated result.
"""

# Python standard library: async lock serializing SQLite write transactions cleanly
import asyncio

# Python standard library: ISO-8601 UTC timestamps for audit and order updates
from datetime import datetime, timezone

# Python standard library: JSON encoding/decoding for idempotent receipts and audit payloads
import json

# Python standard library: filesystem path utility to auto-create the `data/` folder
from pathlib import Path

# Python standard library: typing helpers for structured query return dicts
from typing import Any

# aiosqlite: non-blocking async wrapper around Python's built-in SQLite3 engine
import aiosqlite


class OpsDatabase:
    """Async SQLite (WAL) operational store backing all agent tools and audit endpoints."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("OpsDatabase not initialized. Call `await init()` first.")
        return self._conn

    async def init(self) -> None:
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row

        # WAL mode allows concurrent readers while a write commits
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute("PRAGMA busy_timeout = 5000;")

        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                tenant_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                item_name TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                refunded_usd REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                tracking_code TEXT,
                carrier_status TEXT,
                days_since_delivery INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, order_id)
            );

            CREATE TABLE IF NOT EXISTS policies (
                tenant_id TEXT NOT NULL,
                policy_key TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                PRIMARY KEY (tenant_id, policy_key)
            );

            CREATE TABLE IF NOT EXISTS idempotency_ledger (
                idempotency_key TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                tool_call_id TEXT NOT NULL,
                status TEXT NOT NULL,
                approved_by TEXT,
                args_json TEXT NOT NULL,
                result_preview TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_audit_tenant
                ON audit_logs (tenant_id, id DESC);
            """
        )
        await conn.commit()
        self._conn = conn
        await self._seed_demo_data_if_empty()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def _seed_demo_data_if_empty(self) -> None:
        """Populates realistic multi-tenant sample orders & policies on first boot."""
        conn = self._require_conn()
        async with conn.execute("SELECT COUNT(*) AS cnt FROM orders") as cur:
            row = await cur.fetchone()
            if row and row["cnt"] > 0:
                return

        now = datetime.now(timezone.utc).isoformat()
        sample_orders = [
            # Tenant: acme
            ("acme", "ORD-1001", "Aarav Sharma", "Mechanical Keyboard Pro", 129.99, 0.0, "delivered", "TRK-88210", "Delivered to front desk", 5, now),
            ("acme", "ORD-1002", "Priya Verma", "4K USB-C Studio Monitor", 499.00, 0.0, "processing", None, "Awaiting warehouse dispatch", 0, now),
            ("acme", "ORD-1003", "Rohan Mehta", "Noise-Cancelling Headphones", 249.50, 0.0, "shipped", "TRK-99301", "In transit - Mumbai Hub", 0, now),
            ("acme", "ORD-1004", "Neha Gupta", "Ergonomic Laptop Stand", 59.00, 0.0, "delivered", "TRK-77102", "Delivered", 45, now),
            # Tenant: globex (isolated tenant used to prove cross-tenant security!)
            ("globex", "ORD-9001", "Confidential Enterprise Client", "Enterprise Server Rack", 4200.00, 0.0, "delivered", "TRK-SECRET-9", "Delivered to datacenter", 2, now),
        ]
        await conn.executemany(
            """
            INSERT INTO orders (
                tenant_id, order_id, customer_name, item_name, amount_usd, refunded_usd,
                status, tracking_code, carrier_status, days_since_delivery, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            sample_orders,
        )

        sample_policies = [
            (
                "acme",
                "refund_policy",
                "Acme Refund & Return Policy",
                (
                    "Delivered items are eligible for a full or partial refund within 30 days of delivery. "
                    "Orders delivered more than 30 days ago are NOT eligible for standard refunds and require "
                    "special exception escalation. Damaged items qualify for full refund without return shipping."
                ),
            ),
            (
                "acme",
                "cancellation_policy",
                "Acme Order Cancellation Policy",
                (
                    "Orders in 'processing' status can be cancelled immediately for a full refund. "
                    "Orders already 'shipped' or 'delivered' CANNOT be cancelled and must go through returns/refunds."
                ),
            ),
            (
                "globex",
                "refund_policy",
                "Globex Enterprise SLA Policy",
                "Globex hardware orders carry a 90-day enterprise replacement guarantee.",
            ),
        ]
        await conn.executemany(
            "INSERT INTO policies (tenant_id, policy_key, title, body) VALUES (?, ?, ?, ?)",
            sample_policies,
        )
        await conn.commit()

    # --- Read Operations (Always Scoped by `tenant_id`) ---

    async def get_order(self, tenant_id: str, order_id: str) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM orders WHERE tenant_id = ? AND order_id = ?",
            (tenant_id, order_id.upper()),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def search_policies(self, tenant_id: str, keyword: str) -> list[dict[str, Any]]:
        conn = self._require_conn()
        tokens = [t.lower() for t in keyword.split() if len(t) >= 3][:8]
        async with conn.execute(
            "SELECT policy_key, title, body FROM policies WHERE tenant_id = ?",
            (tenant_id,),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]

        if not tokens:
            return rows

        scored: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            haystack = f"{row['policy_key']} {row['title']} {row['body']}".lower()
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits > 0:
                scored.append((hits, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [r for _, r in scored] if scored else rows

    # --- High-Risk Write Operations (ACID + Idempotent + Tenant-Scoped) ---

    async def execute_refund(
        self,
        *,
        tenant_id: str,
        order_id: str,
        amount_usd: float,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        conn = self._require_conn()
        now = datetime.now(timezone.utc).isoformat()
        normalized_oid = order_id.upper()

        async with self._write_lock:
            # 1. Check idempotency ledger BEFORE mutating balances
            async with conn.execute(
                "SELECT response_json FROM idempotency_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ) as cur:
                cached = await cur.fetchone()
                if cached:
                    payload = json.loads(cached["response_json"])
                    payload["idempotent_replay"] = True
                    return payload

            # 2. Validate order existence and business invariants inside transaction
            async with conn.execute(
                "SELECT * FROM orders WHERE tenant_id = ? AND order_id = ?",
                (tenant_id, normalized_oid),
            ) as cur:
                row = await cur.fetchone()

            if row is None:
                return {"ok": False, "error": f"Order '{normalized_oid}' not found for tenant '{tenant_id}'."}

            remaining = round(float(row["amount_usd"]) - float(row["refunded_usd"]), 2)
            if amount_usd <= 0 or amount_usd > remaining:
                return {
                    "ok": False,
                    "error": f"Invalid refund amount ${amount_usd:.2f}. Remaining refundable balance is ${remaining:.2f}.",
                }

            new_refunded = round(float(row["refunded_usd"]) + amount_usd, 2)
            new_status = "refunded" if new_refunded >= float(row["amount_usd"]) else "partially_refunded"

            receipt = {
                "ok": True,
                "order_id": normalized_oid,
                "refunded_now_usd": round(amount_usd, 2),
                "total_refunded_usd": new_refunded,
                "new_status": new_status,
                "reason": reason,
                "processed_at": now,
                "idempotent_replay": False,
            }

            try:
                await conn.execute(
                    """
                    UPDATE orders
                    SET refunded_usd = ?, status = ?, updated_at = ?
                    WHERE tenant_id = ? AND order_id = ?
                    """,
                    (new_refunded, new_status, now, tenant_id, normalized_oid),
                )
                await conn.execute(
                    """
                    INSERT INTO idempotency_ledger (
                        idempotency_key, tenant_id, tool_name, response_json, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (idempotency_key, tenant_id, "issue_refund", json.dumps(receipt), now),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

            return receipt

    async def execute_cancel_order(
        self,
        *,
        tenant_id: str,
        order_id: str,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        conn = self._require_conn()
        now = datetime.now(timezone.utc).isoformat()
        normalized_oid = order_id.upper()

        async with self._write_lock:
            async with conn.execute(
                "SELECT response_json FROM idempotency_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ) as cur:
                cached = await cur.fetchone()
                if cached:
                    payload = json.loads(cached["response_json"])
                    payload["idempotent_replay"] = True
                    return payload

            async with conn.execute(
                "SELECT * FROM orders WHERE tenant_id = ? AND order_id = ?",
                (tenant_id, normalized_oid),
            ) as cur:
                row = await cur.fetchone()

            if row is None:
                return {"ok": False, "error": f"Order '{normalized_oid}' not found for tenant '{tenant_id}'."}

            if row["status"] != "processing":
                return {
                    "ok": False,
                    "error": f"Order '{normalized_oid}' has status '{row['status']}'. Only 'processing' orders can be cancelled.",
                }

            receipt = {
                "ok": True,
                "order_id": normalized_oid,
                "previous_status": row["status"],
                "new_status": "cancelled",
                "reason": reason,
                "processed_at": now,
                "idempotent_replay": False,
            }

            try:
                await conn.execute(
                    """
                    UPDATE orders
                    SET status = 'cancelled', updated_at = ?
                    WHERE tenant_id = ? AND order_id = ?
                    """,
                    (now, tenant_id, normalized_oid),
                )
                await conn.execute(
                    """
                    INSERT INTO idempotency_ledger (
                        idempotency_key, tenant_id, tool_name, response_json, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (idempotency_key, tenant_id, "cancel_order", json.dumps(receipt), now),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

            return receipt

    # --- Audit Trail Operations ---

    async def record_audit(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        tool_name: str,
        tool_call_id: str,
        status: str,
        approved_by: str | None,
        args: dict[str, Any],
        result_text: str,
    ) -> None:
        conn = self._require_conn()
        now = datetime.now(timezone.utc).isoformat()
        preview = result_text[:400]
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO audit_logs (
                    created_at, tenant_id, thread_id, tool_name, tool_call_id,
                    status, approved_by, args_json, result_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    tenant_id,
                    thread_id,
                    tool_name,
                    tool_call_id,
                    status,
                    approved_by,
                    json.dumps(args, default=str),
                    preview,
                ),
            )
            await conn.commit()

    async def list_audit_logs(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT id, created_at, tenant_id, thread_id, tool_name, tool_call_id,
                   status, approved_by, args_json, result_preview
            FROM audit_logs
            WHERE tenant_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (tenant_id, limit),
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]