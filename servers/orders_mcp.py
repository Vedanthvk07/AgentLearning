"""Orders MCP server (FastMCP, streamable HTTP) over data/shop.db.

Usage: uv run python servers/orders_mcp.py   ->  http://127.0.0.1:8000/mcp

SECURITY MODEL: tools never take a customer_id argument. The caller's identity comes
from the X-Customer-Id HTTP header, which the agent host sets from graph state (see
agents/orders.py). The LLM writes tool *arguments* but can't touch headers, so even a
prompt-injected "show me order 1001" can only ever see the verified customer's rows.
(In production the header would be a signed token, not a raw id.)
"""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from mcp.server.fastmcp import Context, FastMCP

DB = Path(os.getenv("SHOP_DB", Path(__file__).resolve().parents[1] / "data" / "shop.db"))
NOT_VERIFIED = {"error": "Customer not verified. Ask for their order number and email first."}

mcp = FastMCP("orders", host="127.0.0.1", port=int(os.getenv("ORDERS_MCP_PORT", "8000")))


def _customer_id(ctx: Context) -> str | None:
    # Context is injected by FastMCP (type-hinted param, hidden from the tool schema).
    # For HTTP transports, request_context.request is the underlying Starlette request.
    request = ctx.request_context.request
    return (request.headers.get("x-customer-id") or None) if request else None


def _rows(sql: str, *params) -> list[dict]:
    with closing(sqlite3.connect(DB)) as conn:
        conn.row_factory = sqlite3.Row  # rows behave like dicts
        return [dict(r) for r in conn.execute(sql, params)]


def _own_order(order_id: str, cid: str) -> dict | None:
    # "AND customer_id = ?" is the actual access check. Someone else's order and a
    # nonexistent order look identical to the caller, so ids can't be probed.
    rows = _rows("SELECT * FROM orders WHERE id = ? AND customer_id = ?", order_id, cid)
    return rows[0] if rows else None


def _not_found(order_id: str) -> dict:
    return {"error": f"Order {order_id} not found on this customer's account."}


@mcp.tool()
def get_customer(email: str, ctx: Context, order_id: str = "", zip: str = "") -> dict:
    """Get a customer profile by email. Unverified callers must also give a matching order_id or zip."""
    mismatch = {"error": "Those details don't match our records."}
    rows = _rows("SELECT id, name, email, zip FROM customers WHERE lower(email) = lower(?)", email.strip())
    if not rows:
        return mismatch  # same message as a wrong proof: can't probe which emails exist
    customer = rows[0]
    if cid := _customer_id(ctx):  # already verified caller: may only see themselves
        return customer if customer["id"] == cid else mismatch
    # Unverified caller (the verify step): email alone isn't proof; need an order or ZIP.
    owns_order = bool(order_id) and _own_order(order_id.strip(), customer["id"]) is not None
    if owns_order or (zip and zip.strip() == customer["zip"]):
        return customer
    return mismatch


@mcp.tool()
def list_orders(ctx: Context) -> list[dict] | dict:
    """List the signed-in customer's orders (newest first)."""
    if not (cid := _customer_id(ctx)):
        return NOT_VERIFIED
    return _rows("SELECT id, item, total, status, ordered_at FROM orders WHERE customer_id = ? ORDER BY ordered_at DESC", cid)


@mcp.tool()
def get_order(order_id: str, ctx: Context) -> dict:
    """Get what was ordered: item, total, status and order date. For delivery/location, use track_shipment."""
    if not (cid := _customer_id(ctx)):
        return NOT_VERIFIED
    if not (o := _own_order(order_id, cid)):
        return _not_found(order_id)
    # Shipping fields deliberately left out: one tool per job makes tool choice predictable.
    return {k: o[k] for k in ("id", "item", "total", "status", "ordered_at")}


@mcp.tool()
def track_shipment(order_id: str, ctx: Context) -> dict:
    """Where is my order? Get shipping status, carrier, tracking number, ETA and latest scan."""
    if not (cid := _customer_id(ctx)):
        return NOT_VERIFIED
    if not (o := _own_order(order_id, cid)):
        return _not_found(order_id)
    if o["status"] in ("processing", "cancelled"):
        return {"order_id": order_id, "status": o["status"], "eta": o["eta"], "note": "Not shipped."}
    return {k: o[k] for k in ("id", "status", "carrier", "tracking_number", "eta", "last_scan")}


@mcp.tool()
def cancel_order(order_id: str, ctx: Context) -> dict:
    """Cancel one of the customer's orders. Only possible while status is 'processing'."""
    if not (cid := _customer_id(ctx)):
        return NOT_VERIFIED
    if not (o := _own_order(order_id, cid)):
        return _not_found(order_id)
    if o["status"] != "processing":
        return {"error": f"Order {order_id} is {o['status']} and can no longer be cancelled."}
    with closing(sqlite3.connect(DB)) as conn, conn:  # inner `conn` = transaction, commits on exit
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ? AND customer_id = ?", (order_id, cid))
    return {"order_id": order_id, "status": "cancelled"}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
