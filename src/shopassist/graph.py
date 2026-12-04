"""Main ShopAssist graph.

START -> router --(one edge per intent, run in parallel)--> knowledge     (policy_question)
                                                         -> verify -> orders  (order_help, returns)
                                                         -> handoff       (human)
                                                         -> chatbot       (chitchat)
"""

import os
from typing import Literal

import aiosqlite
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from shopassist.agents.knowledge import make_knowledge_graph
from shopassist.agents.orders import make_orders_agent
from shopassist.agents.verify import make_verify_graph
from shopassist.config import get_model
from shopassist.state import State

SYSTEM_PROMPT = "You are ShopAssist, a friendly support agent for an online electronics store. Be concise."
ORDER_INTENTS = {"order_help", "returns"}  # need a verified customer
Intent = Literal["policy_question", "order_help", "returns", "human", "chitchat"]

ROUTER_PROMPT = """Split the customer's latest message into one task per intent:
- policy_question: general store policy (returns window, shipping costs, warranty, payments...)
- order_help: about one of their own orders (status, tracking, details, cancelling)
- returns: wants to return or get a refund for one of their own orders
- human: asks for a person
- chitchat: greetings, thanks, small talk
Write each task's question so it stands alone."""


class Task(BaseModel):
    intent: Intent
    question: str = Field(description="The part of the message for this intent, rewritten to stand alone")


class Route(BaseModel):
    tasks: list[Task] = Field(min_length=1)


def make_graph(checkpointer: BaseCheckpointSaver | None = None, *, chat_model: BaseChatModel | None = None,
               router_model: BaseChatModel | None = None, knowledge=None, verify=None, orders_agent=None):
    """All dependencies are injectable so tests can swap in fakes."""
    chat_model = chat_model or get_model()
    router_model = router_model or get_model(fast=True)
    knowledge = knowledge or make_knowledge_graph()
    verify = verify or make_verify_graph()
    agents = {"orders": orders_agent}  # filled lazily: loading MCP tools is async

    def router(state: State) -> dict:
        recent = state["messages"][-6:]  # a little history so "and the other one?" makes sense
        route = router_model.with_structured_output(Route).invoke([SystemMessage(ROUTER_PROMPT), *recent])
        tasks = [t.model_dump() for t in route.tasks]
        return {"tasks": tasks, "intent": tasks[0]["intent"]}

    def fan_out(state: State) -> list[str]:
        # Returning a LIST from a conditional edge runs all those nodes in parallel in
        # the same step. Their {"messages": [...]} writes don't clash because the
        # add_messages reducer merges them (a plain field would raise on two writes).
        intents = {t["intent"] for t in state["tasks"]}
        targets = []
        if "policy_question" in intents:
            targets.append("knowledge")  # no verification needed for general policy
        if intents & ORDER_INTENTS:
            targets.append("orders" if state.get("verified") else "verify")
        if "human" in intents:
            targets.append("handoff")
        if "chitchat" in intents:
            targets.append("chatbot")
        return targets

    def questions(state: State, intents: set[str]) -> list[str]:
        return [t["question"] for t in state["tasks"] if t["intent"] in intents]

    async def knowledge_node(state: State) -> dict:
        # Subgraph with a DIFFERENT schema ({question} -> {answer}), so we call it from a
        # wrapper node that translates state, instead of adding it as a node directly.
        answers = [(await knowledge.ainvoke({"question": q}))["answer"] for q in questions(state, {"policy_question"})]
        return {"messages": [AIMessage("\n\n".join(answers), name="knowledge")]}

    async def orders_node(state: State) -> dict:
        if agents["orders"] is None:
            agents["orders"] = await make_orders_agent()
        q = " ".join(questions(state, ORDER_INTENTS))
        out = await agents["orders"].ainvoke({"messages": [HumanMessage(q)], "customer_id": state["customer_id"]})
        return {"messages": [AIMessage(out["messages"][-1].text, name="orders")]}

    def handoff(state: State) -> dict:
        return {"messages": [AIMessage("I'll connect you with a human agent. Someone will reply shortly.", name="handoff")]}

    def chatbot(state: State) -> dict:
        # The system prompt is prepended per call, not stored in state, so it never
        # piles up in history and can be changed without touching old threads.
        return {"messages": [chat_model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])]}

    def after_verify(state: State) -> str:
        return "orders" if state.get("verified") else END

    builder = StateGraph(State)
    builder.add_node("router", router)
    builder.add_node("knowledge", knowledge_node)
    # verify shares keys with State (messages, verified, customer_id), so the compiled
    # subgraph is added AS a node. Its interrupts pause the parent graph too.
    builder.add_node("verify", verify)
    builder.add_node("orders", orders_node)
    builder.add_node("handoff", handoff)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", fan_out, ["knowledge", "verify", "orders", "handoff", "chatbot"])
    builder.add_conditional_edges("verify", after_verify, ["orders", END])
    for node in ("knowledge", "orders", "handoff", "chatbot"):
        builder.add_edge(node, END)

    # CHECKPOINTS: with a checkpointer, LangGraph saves a snapshot of the full state
    # after every step, keyed by config["configurable"]["thread_id"]. The next call with
    # the same thread_id resumes from it, so `verified` survives across turns, and
    # interrupt() can pause mid-graph and pick up later from the saved snapshot.
    return builder.compile(checkpointer=checkpointer)


async def sqlite_checkpointer(path: str | None = None) -> AsyncSqliteSaver:
    # Async saver because nodes are async (MCP tools are async-only). The sync
    # SqliteSaver doesn't implement the async methods that ainvoke/astream need.
    path = path or os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
    return AsyncSqliteSaver(await aiosqlite.connect(path))


# For `langgraph dev`: no checkpointer, because the dev server persists threads itself
# and refuses graphs that bring their own. The CLI uses make_graph(await sqlite_checkpointer()).
graph = make_graph()
