from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

from shopassist.graph import make_graph, sqlite_checkpointer
from shopassist.state import State


class RecordingFakeModel(GenericFakeChatModel):
    """Fake that remembers what it was sent, so we can check history was loaded."""

    seen: list = []

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def test_add_messages_appends():
    reducer = State.__annotations__["messages"].__metadata__[0]
    merged = reducer([HumanMessage("hi", id="1")], [AIMessage("hello", id="2")])
    assert [m.content for m in merged] == ["hi", "hello"]


def test_sqlite_checkpoint_resumes_thread(tmp_path):
    model = RecordingFakeModel(messages=iter(["Hello!", "You said hi earlier."]), seen=[])
    db = str(tmp_path / "cp.sqlite")
    cfg = {"configurable": {"thread_id": "t1"}}

    make_graph(sqlite_checkpointer(db), model).invoke({"messages": [("user", "hi")]}, cfg)
    # New graph + new connection: the only way it knows turn 1 is the SQLite file.
    out = make_graph(sqlite_checkpointer(db), model).invoke({"messages": [("user", "what did I say?")]}, cfg)

    assert [m.content for m in out["messages"]] == ["hi", "Hello!", "what did I say?", "You said hi earlier."]
    second_call = model.seen[1]
    assert isinstance(second_call[0], SystemMessage) and len(second_call) == 4  # system + 3 history msgs


def test_stream_messages_yields_tokens():
    graph = make_graph(model=GenericFakeChatModel(messages=iter(["Hi there friend"])))
    chunks = [
        c for c, meta in graph.stream({"messages": [("user", "hi")]}, stream_mode="messages")
        if isinstance(c, AIMessageChunk) and meta["langgraph_node"] == "chatbot"
    ]
    assert len(chunks) > 1 and "".join(c.text for c in chunks) == "Hi there friend"
