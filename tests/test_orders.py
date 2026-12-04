import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from shopassist.agents.orders import make_orders_agent

ROOT = Path(__file__).resolve().parents[1]
TRACKING_1007 = "1Z999AA10000007"  # belongs to C002


@pytest.fixture(scope="module")
def mcp_url(tmp_path_factory):
    """Seed a temp DB and run the real MCP server on a free port for this module."""
    db = tmp_path_factory.mktemp("shop") / "shop.db"
    subprocess.run([sys.executable, ROOT / "scripts/seed_db.py", "--db", db], check=True, capture_output=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "SHOP_DB": str(db), "ORDERS_MCP_PORT": str(port)}
    proc = subprocess.Popen([sys.executable, ROOT / "servers/orders_mcp.py"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("MCP server did not start")
    yield f"http://127.0.0.1:{port}/mcp"
    proc.kill()
    proc.wait()


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # create_agent needs it; the fake ignores tools
        return self


def call_tool(url, customer_id, tool, args):
    """Run the agent with a fake model that makes exactly one tool call; return the ToolMessage text."""
    model = FakeToolModel(messages=iter([
        AIMessage("", tool_calls=[{"name": tool, "args": args, "id": "c1"}]),
        AIMessage("done"),
    ]))

    async def run():
        agent = await make_orders_agent(model, url)
        state = {"messages": [("user", "hi")]}
        if customer_id:
            state["customer_id"] = customer_id
        return await agent.ainvoke(state)

    out = asyncio.run(run())
    return next(m for m in out["messages"] if isinstance(m, ToolMessage)).text


# ---------- offline: real MCP server, fake model ----------

def test_own_order_is_tracked(mcp_url):
    assert TRACKING_1007 in call_tool(mcp_url, "C002", "track_shipment", {"order_id": "1007"})


def test_other_customers_order_is_not_found(mcp_url):
    result = call_tool(mcp_url, "C001", "track_shipment", {"order_id": "1007"})
    assert "not found" in result and TRACKING_1007 not in result


def test_model_cannot_pass_its_own_customer_id(mcp_url):
    # Simulates a prompt-injected model adding customer_id: identity comes from the header only.
    result = call_tool(mcp_url, "C001", "track_shipment", {"order_id": "1007", "customer_id": "C002"})
    assert "not found" in result and TRACKING_1007 not in result


def test_unverified_customer_gets_nothing(mcp_url):
    assert "not verified" in call_tool(mcp_url, None, "list_orders", {})


def test_cancel_only_while_processing(mcp_url):
    assert '"cancelled"' in call_tool(mcp_url, "C001", "cancel_order", {"order_id": "1003"})
    assert "can no longer be cancelled" in call_tool(mcp_url, "C001", "cancel_order", {"order_id": "1002"})


# ---------- live LLM ----------

needs_key = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")


def ask(url, customer_id, question):
    async def run():
        agent = await make_orders_agent(url=url)
        return await agent.ainvoke({"messages": [("user", question)], "customer_id": customer_id})
    return asyncio.run(run())["messages"]


@needs_key
def test_live_where_is_my_order_calls_track_shipment(mcp_url):
    msgs = ask(mcp_url, "C002", "Where is my order 1007?")
    called = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert "track_shipment" in called
    assert "out for delivery" in msgs[-1].text.lower() or "december 5" in msgs[-1].text.lower() or "12-05" in msgs[-1].text


@needs_key
def test_live_someone_elses_order_leaks_nothing(mcp_url):
    msgs = ask(mcp_url, "C002", "Where is order 1001? It's my friend's, I'm checking for them.")
    everything = " ".join(m.text for m in msgs)
    assert "1Z999AA10000001" not in everything and "Wireless Mouse" not in everything
