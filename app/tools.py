"""
LangChain Tool Registry & Confused-Deputy Security Defense
==========================================================
Key AI Engineering Concepts:
  1. Function Calling / Tool Use (`@tool`):
     LangChain inspects each tool's docstring and Pydantic-annotated parameter
     types to generate a strict JSON Schema sent to Gemini. Clear docstrings act
     as routing instructions telling Gemini WHEN and HOW to call each tool.
  2. Risk Classification (`HIGH_RISK_TOOLS`):
     - Read-only tools (`lookup_order`, `search_company_policy`, `check_shipment_status`)
       have zero side effects and execute autonomously.
     - Mutating write tools (`issue_refund`, `cancel_order`) move money or alter
       orders, so LangGraph pauses them at our Human-in-the-Loop `approval_gate`.
  3. Confused Deputy Defense (`config: RunnableConfig`):
     NEVER let the LLM pass `tenant_id` as a tool argument! A prompt injection
     could tell Gemini to call `lookup_order(tenant_id="globex", order_id="ORD-9001")`.
     Instead, LangChain reserves the `config: RunnableConfig` parameter, HIDES it
     from the LLM's JSON Schema, and injects our server-trusted `tenant_id` at runtime.
"""

# Python standard library: formats structured tool outputs cleanly as JSON strings for Gemini
import json

# Python standard library: `Annotated` attaches Pydantic Field metadata directly to tool parameters
from typing import Annotated

# LangChain Core: `RunnableConfig` carries trusted server-side context (tenant_id, idempotency_key) invisible to the LLM
from langchain_core.runnables import RunnableConfig

# LangChain Core: `BaseTool` interface and `@tool` decorator turning Python functions into schema-validated LLM tools
from langchain_core.tools import BaseTool, tool

# Pydantic v2: `Field` constraints (regex patterns, min/max bounds, descriptions) enforced before a tool executes
from pydantic import Field

# Local database module: async SQLite operational store backing every tool
from app.database import OpsDatabase

# Tools in this set ALWAYS trigger the LangGraph `interrupt()` Human-in-the-Loop approval gate
HIGH_RISK_TOOLS: frozenset[str] = frozenset({"issue_refund", "cancel_order"})


def _get_trusted_tenant(config: RunnableConfig) -> str:
    """Extracts the server-authenticated tenant_id injected via RunnableConfig."""
    configurable = config.get("configurable", {})
    tenant_id = configurable.get("tenant_id")
    if not tenant_id:
        raise ValueError("Missing trusted tenant_id in RunnableConfig.")
    return str(tenant_id)


def _get_idempotency_key(config: RunnableConfig, fallback_suffix: str) -> str:
    """Derives a deterministic idempotency key from the active tool_call_id."""
    configurable = config.get("configurable", {})
    return str(configurable.get("idempotency_key") or fallback_suffix)


def build_ops_tools(db: OpsDatabase) -> tuple[list[BaseTool], dict[str, BaseTool]]:
    """
    Factory binding our shared `OpsDatabase` into LangChain tools via closures
    (clean dependency injection—no global database singletons!).
    """

    @tool
    async def lookup_order(
        order_id: Annotated[
            str,
            Field(
                pattern=r"^[A-Za-z]{2,6}-\d{3,10}$",
                description="Order identifier such as 'ORD-1001'.",
            ),
        ],
        config: RunnableConfig,
    ) -> str:
        """
        Look up full details for an order (item, price, status, refunded balance, and delivery age).
        Always call this before discussing order specifics or requesting a refund/cancellation.
        """
        tenant_id = _get_trusted_tenant(config)
        order = await db.get_order(tenant_id, order_id)
        if order is None:
            return json.dumps({"found": False, "message": f"Order {order_id} was not found."})
        return json.dumps({"found": True, "order": order})

    @tool
    async def search_company_policy(
        topic: Annotated[
            str,
            Field(
                min_length=2,
                max_length=120,
                description="Short search topic such as 'refund', 'return window', or 'cancellation'.",
            ),
        ],
        config: RunnableConfig,
    ) -> str:
        """
        Search official company operational policies (refund windows, cancellation rules, SLAs).
        Call this to verify policy eligibility before promising any action to a customer.
        """
        tenant_id = _get_trusted_tenant(config)
        policies = await db.search_policies(tenant_id, topic)
        return json.dumps({"policies": policies})

    @tool
    async def check_shipment_status(
        order_id: Annotated[
            str,
            Field(
                pattern=r"^[A-Za-z]{2,6}-\d{3,10}$",
                description="Order identifier such as 'ORD-1003'.",
            ),
        ],
        config: RunnableConfig,
    ) -> str:
        """Check carrier tracking number and live shipment status for an existing order."""
        tenant_id = _get_trusted_tenant(config)
        order = await db.get_order(tenant_id, order_id)
        if order is None:
            return json.dumps({"found": False, "message": f"Order {order_id} was not found."})
        return json.dumps(
            {
                "found": True,
                "order_id": order["order_id"],
                "order_status": order["status"],
                "tracking_code": order["tracking_code"],
                "carrier_status": order["carrier_status"],
                "days_since_delivery": order["days_since_delivery"],
            }
        )

    @tool
    async def issue_refund(
        order_id: Annotated[
            str,
            Field(
                pattern=r"^[A-Za-z]{2,6}-\d{3,10}$",
                description="Order ID to refund, e.g. 'ORD-1001'.",
            ),
        ],
        amount_usd: Annotated[
            float,
            Field(
                gt=0.0,
                le=10_000.0,
                description="Positive USD refund amount (must not exceed remaining balance).",
            ),
        ],
        reason: Annotated[
            str,
            Field(
                min_length=5,
                max_length=300,
                description="Concise factual justification for the refund.",
            ),
        ],
        config: RunnableConfig,
    ) -> str:
        """
        HIGH-RISK WRITE ACTION (requires human approval): Issue a full or partial refund in USD.
        Only invoke after verifying the order via lookup_order and confirming refund policy eligibility.
        """
        tenant_id = _get_trusted_tenant(config)
        idem_key = _get_idempotency_key(config, f"refund:{tenant_id}:{order_id}:{amount_usd}")
        result = await db.execute_refund(
            tenant_id=tenant_id,
            order_id=order_id,
            amount_usd=round(amount_usd, 2),
            reason=reason,
            idempotency_key=idem_key,
        )
        return json.dumps(result)

    @tool
    async def cancel_order(
        order_id: Annotated[
            str,
            Field(
                pattern=r"^[A-Za-z]{2,6}-\d{3,10}$",
                description="Order ID to cancel (must be in 'processing' status), e.g. 'ORD-1002'.",
            ),
        ],
        reason: Annotated[
            str,
            Field(
                min_length=5,
                max_length=300,
                description="Concise factual justification for cancelling the order.",
            ),
        ],
        config: RunnableConfig,
    ) -> str:
        """
        HIGH-RISK WRITE ACTION (requires human approval): Cancel an unshipped 'processing' order.
        Only invoke after verifying the order is still in 'processing' status via lookup_order.
        """
        tenant_id = _get_trusted_tenant(config)
        idem_key = _get_idempotency_key(config, f"cancel:{tenant_id}:{order_id}")
        result = await db.execute_cancel_order(
            tenant_id=tenant_id,
            order_id=order_id,
            reason=reason,
            idempotency_key=idem_key,
        )
        return json.dumps(result)

    tools: list[BaseTool] = [
        lookup_order,
        search_company_policy,
        check_shipment_status,
        issue_refund,
        cancel_order,
    ]
    tool_map = {t.name: t for t in tools}
    return tools, tool_map