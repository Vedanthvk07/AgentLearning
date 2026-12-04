"""Verify subgraph: deterministic identity check (no LLM).

extract slots from the user's message
  -> ask_email (interrupt) if missing
  -> ask_proof (interrupt) if missing      proof = order number or ZIP
  -> check via get_customer
       match         -> verified=True, customer_id set
       no match      -> clear slots, ask again (max 3 attempts in total)
       3 failures    -> polite failure message, verified stays False
"""

import json
import re
from typing import Annotated, Awaitable, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from shopassist.agents.orders import mcp_client

MAX_ATTEMPTS = 3
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
ORDER_ID = re.compile(r"\b\d{4}\b")  # our order ids are 4 digits
ZIP = re.compile(r"\b\d{5}\b")  # US ZIP codes are 5 digits

Lookup = Callable[[str, str, str], Awaitable[dict | None]]  # (email, order_id, zip) -> customer or None


class VerifyInput(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    verified: bool
    customer_id: str | None


class VerifyOutput(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    verified: bool
    customer_id: str | None


class VerifyState(VerifyInput, total=False):
    # Private slots: not in the parent State, so they never leave this subgraph
    # (the parent only receives VerifyOutput keys). Keeps email out of the main state.
    email: str | None
    order_id: str | None
    zip: str | None
    attempts: int


def _slots(text: str) -> dict:
    """Pull whatever slots appear in free text. Only returns the ones found."""
    found = {}
    if m := EMAIL.search(text):
        found["email"] = m.group()
        text = text.replace(m.group(), " ")  # so digits inside the email aren't read as ids
    if m := ZIP.search(text):
        found["zip"] = m.group()
    elif m := ORDER_ID.search(text):
        found["order_id"] = m.group()
    return found


async def mcp_lookup(email: str, order_id: str, zip: str) -> dict | None:
    # Calls the MCP tool directly through a session (no agent, no LLM, no interceptor):
    # this code is trusted, so it's allowed to send email + proof without a customer id.
    async with mcp_client().session("orders") as session:
        result = await session.call_tool("get_customer", {"email": email, "order_id": order_id, "zip": zip})
    data = json.loads(result.content[0].text)
    return None if "error" in data else data


def make_verify_graph(lookup: Lookup = mcp_lookup, checkpointer=None):
    # checkpointer only for running standalone (tests). As a node in the parent graph
    # it's left None and the subgraph uses the parent's checkpointer automatically.
    def extract(state: VerifyState) -> dict:
        last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        return {"attempts": 0, **_slots(last_human.text if last_human else "")}

    def next_step(state: VerifyState) -> str:
        if state.get("verified"):
            return END
        if state.get("attempts", 0) >= MAX_ATTEMPTS:
            return "fail"
        if not state.get("email"):
            return "ask_email"
        if not (state.get("order_id") or state.get("zip")):
            return "ask_proof"
        return "check"

    def ask_email(state: VerifyState) -> dict:
        # interrupt() pauses the whole graph and hands this value to the client. On
        # resume (Command(resume=answer)) the node re-runs from the top and interrupt()
        # returns the answer instead of pausing. So: nothing with side effects before it.
        retry = "Those details didn't match. " if state["attempts"] else ""
        answer = interrupt(f"{retry}To help with your order I need to verify you. What's the email on your account?")
        found = _slots(str(answer))
        if "email" not in found:
            return {"attempts": state["attempts"] + 1}  # junk answers count, so the loop is bounded
        return found  # may also contain an order id / ZIP if they gave both at once

    def ask_proof(state: VerifyState) -> dict:
        answer = interrupt("Thanks. Please give an order number or the ZIP code on your account.")
        found = {k: v for k, v in _slots(str(answer)).items() if k != "email"}
        return found or {"attempts": state["attempts"] + 1}

    async def check(state: VerifyState) -> dict:
        customer = await lookup(state["email"], state.get("order_id") or "", state.get("zip") or "")
        if customer:
            return {"verified": True, "customer_id": customer["id"],
                    "messages": [AIMessage(f"Thanks {customer['name'].split()[0]}, you're verified.", name="verify")]}
        # Clear everything so the next round asks for both again.
        return {"attempts": state["attempts"] + 1, "email": None, "order_id": None, "zip": None}

    def fail(state: VerifyState) -> dict:
        return {"messages": [AIMessage(
            "Sorry, I couldn't verify your identity. I can connect you with a human agent if you'd like.",
            name="verify")]}

    builder = StateGraph(VerifyState, input_schema=VerifyInput, output_schema=VerifyOutput)
    for fn in (extract, ask_email, ask_proof, check, fail):
        builder.add_node(fn.__name__, fn)
    builder.add_edge(START, "extract")
    # Every slot-filling node loops back through next_step, which picks the first missing piece.
    targets = ["ask_email", "ask_proof", "check", "fail", END]
    for node in ("extract", "ask_email", "ask_proof", "check"):
        builder.add_conditional_edges(node, next_step, targets)
    builder.add_edge("fail", END)
    return builder.compile(checkpointer=checkpointer)
