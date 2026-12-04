import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from conftest import needs_key
from shopassist.agents.verify import make_verify_graph
from shopassist.config import get_model
from shopassist.graph import ROUTER_PROMPT, Route, make_graph, sqlite_checkpointer
from shopassist.state import State
from test_verify import fake_lookup


class FakeRouter:
    """Returns scripted routes: list of [(intent, question), ...] per call."""

    def __init__(self, *routes):
        self.routes = iter(routes)

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: Route(tasks=[{"intent": i, "question": q} for i, q in next(self.routes)]))


class FakeOrdersAgent:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, state):
        self.calls.append(state)
        return {"messages": [AIMessage("Order 1007 is out for delivery.")]}


fake_knowledge = RunnableLambda(lambda x: {"answer": f"Policy answer: {x['question']} [returns]"})


def build(router, checkpointer=None, chat=None):
    orders = FakeOrdersAgent()
    graph = make_graph(checkpointer or InMemorySaver(), router_model=router, knowledge=fake_knowledge,
                       verify=make_verify_graph(fake_lookup), orders_agent=orders,
                       chat_model=chat or GenericFakeChatModel(messages=iter(["Hello!", "Hi again!"])))
    return graph, orders


def run(graph, inputs, cfg={"configurable": {"thread_id": "t"}}):
    """Send each input in order (a message, or a resume answer if paused). Returns final state values."""
    async def go():
        for item in inputs:
            paused = (await graph.aget_state(cfg)).interrupts
            await graph.ainvoke(Command(resume=item) if paused else {"messages": [("user", item)]}, cfg)
        return await graph.aget_state(cfg)
    return asyncio.run(go())


def test_add_messages_appends():
    reducer = State.__annotations__["messages"].__metadata__[0]
    merged = reducer([HumanMessage("hi", id="1")], [AIMessage("hello", id="2")])
    assert [m.content for m in merged] == ["hi", "hello"]


def test_policy_question_skips_verification():
    graph, orders = build(FakeRouter([("policy_question", "What is the return window?")]))
    snap = run(graph, ["What's your return window?"])
    assert not snap.interrupts and not snap.values.get("verified")
    assert snap.values["messages"][-1].text.startswith("Policy answer")
    assert orders.calls == []


def test_two_intents_answered_after_verification():
    q = "What's the return window? Also where is my order 1007?"
    graph, orders = build(FakeRouter([("policy_question", "What is the return window?"),
                                      ("order_help", "Where is order 1007?")]))
    snap = run(graph, [q])
    assert snap.interrupts and "email" in snap.interrupts[0].value  # order id was in the message; only email missing

    snap = run(graph, ["priya.nair@example.com"])
    texts = [m.text for m in snap.values["messages"]]
    assert any(t.startswith("Policy answer") for t in texts)  # both intents answered
    assert texts[-1] == "Order 1007 is out for delivery."
    assert snap.values["customer_id"] == "C002" and orders.calls[0]["customer_id"] == "C002"
    assert "email" not in snap.values  # verify's private slots don't leak into main state


def test_verified_thread_skips_verify_next_time():
    graph, orders = build(FakeRouter([("order_help", "Where is order 1007?")], [("order_help", "Cancel order 1006")]))
    run(graph, ["Where is my order 1007?", "priya.nair@example.com"])
    snap = run(graph, ["Cancel order 1006 please"])
    assert not snap.interrupts and len(orders.calls) == 2


def test_sqlite_checkpoint_resumes_thread(tmp_path):
    db = str(tmp_path / "cp.sqlite")
    route = [("chitchat", "hi")]

    async def turn(text):
        cp = await sqlite_checkpointer(db)  # fresh connection each turn: state must come from the file
        try:
            graph, _ = build(FakeRouter(route), cp, GenericFakeChatModel(messages=iter(["Hello!"])))
            return await graph.ainvoke({"messages": [("user", text)]}, {"configurable": {"thread_id": "t1"}})
        finally:
            await cp.conn.close()

    asyncio.run(turn("hi"))
    out = asyncio.run(turn("hi again"))
    assert [m.text for m in out["messages"]] == ["hi", "Hello!", "hi again", "Hello!"]


@needs_key
def test_live_router_splits_two_intents():
    msg = HumanMessage("How long is the warranty on headphones, and can you cancel my order 1006?")
    route = get_model(fast=True).with_structured_output(Route).invoke([("system", ROUTER_PROMPT), msg])
    assert {t.intent for t in route.tasks} == {"policy_question", "order_help"}
