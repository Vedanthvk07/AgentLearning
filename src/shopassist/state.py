from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    # REDUCERS: when a node returns {"key": value}, LangGraph must merge it into the
    # existing state. With no reducer, the new value simply OVERWRITES the old one.
    # Annotated[type, reducer] attaches a merge function: new_state = reducer(old, update).
    #
    # add_messages APPENDS new messages instead of overwriting the list, so a node can
    # return just {"messages": [ai_reply]}. It also matches by message id: a message
    # with an existing id REPLACES that message (useful for edits), and RemoveMessage
    # deletes one. It also converts dicts like {"role": "user", ...} into Message objects.
    messages: Annotated[list[AnyMessage], add_messages]

    # Plain fields (no reducer) -> last write wins.
    customer_id: str | None  # set once the customer identifies themselves
    verified: bool  # True after identity check (order # + email/ZIP, per privacy policy)
    intent: str | None  # primary intent of the latest message, set by the router
    tasks: list[dict]  # router output: [{"intent": ..., "question": ...}], one per intent
    summary: str  # rolling summary of older turns, to keep the prompt short later

# total=False: keys are optional, so callers can start a thread with only messages.
