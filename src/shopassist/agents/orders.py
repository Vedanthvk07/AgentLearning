"""Orders agent: create_agent + tools loaded from the orders MCP server.

Needs the server running: uv run python servers/orders_mcp.py
"""

import os
from typing import NotRequired

from langchain.agents import AgentState, create_agent
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

from shopassist.config import get_model

SYSTEM_PROMPT = (
    "You are ShopAssist's orders agent. Use the tools for any order or shipping detail; never guess. "
    "If a tool says an order isn't found, tell the customer it isn't on their account. "
    "Ask the customer to confirm before cancelling an order."
)


class OrdersState(AgentState):
    # Extra state field on top of create_agent's default {messages}. Set by whoever
    # verified the customer (later: the parent graph; for now: Studio input / tests).
    customer_id: NotRequired[str]


async def scope_to_customer(request: MCPToolCallRequest, handler):
    """Interceptor: runs around every MCP tool call made by the agent.

    request.runtime is the LangGraph ToolRuntime, so we can read graph state here.
    We put customer_id in a header (not in args) so the model can't change it.
    """
    state = getattr(request.runtime, "state", None) or {}
    headers = {**(request.headers or {}), "X-Customer-Id": state.get("customer_id") or ""}
    return await handler(request.override(headers=headers))


def mcp_client(url: str | None = None) -> MultiServerMCPClient:
    url = url or os.getenv("ORDERS_MCP_URL", "http://127.0.0.1:8000/mcp")
    return MultiServerMCPClient(
        {"orders": {"transport": "streamable_http", "url": url}},
        tool_interceptors=[scope_to_customer],
    )


async def make_orders_agent(model: BaseChatModel | None = None, url: str | None = None):
    # get_tools() asks the server for its tool list (names, descriptions, JSON schemas)
    # and wraps each as a LangChain tool. Each call opens its own MCP session.
    tools = await mcp_client(url).get_tools()
    return create_agent(model or get_model(), tools, system_prompt=SYSTEM_PROMPT,
                        state_schema=OrdersState, name="orders")


async def graph():
    # langgraph.json points here. An async *factory* instead of a module-level graph,
    # because loading MCP tools is async; langgraph dev awaits it when building the graph.
    return await make_orders_agent()
