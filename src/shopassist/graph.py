import os
import sqlite3

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from shopassist.config import get_model
from shopassist.state import State

SYSTEM_PROMPT = "You are ShopAssist, a friendly support agent for an online electronics store. Be concise."


def make_graph(checkpointer: BaseCheckpointSaver | None = None, model: BaseChatModel | None = None):
    model = model or get_model()

    def chatbot(state: State) -> dict:
        # The system prompt is prepended per call, not stored in state, so it never
        # piles up in history and can be changed without touching old threads.
        reply = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}  # add_messages appends this to the history

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)

    # CHECKPOINTS: with a checkpointer, LangGraph saves a snapshot of the full state
    # after every step (super-step), keyed by config["configurable"]["thread_id"].
    # The next invoke with the same thread_id loads the latest snapshot first, so the
    # conversation continues; a new thread_id starts fresh. Snapshots are also what
    # make interrupt() (pause/resume), time travel, and get_state() possible.
    return builder.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str | None = None) -> SqliteSaver:
    path = path or os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
    # check_same_thread=False is safe here: SqliteSaver guards the connection with its own lock.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


# For `langgraph dev`: no checkpointer, because the dev server persists threads itself
# and refuses graphs that bring their own. The CLI uses make_graph(sqlite_checkpointer()).
graph = make_graph()
