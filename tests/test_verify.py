import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from shopassist.agents import verify as verify_mod
from shopassist.agents.verify import make_verify_graph, mcp_lookup

PRIYA = {"id": "C002", "name": "Priya Nair", "email": "priya.nair@example.com", "zip": "60601"}


async def fake_lookup(email, order_id, zip):
    ok = email == PRIYA["email"] and (order_id == "1007" or zip == "60601")
    return PRIYA if ok else None


def drive(first_message, answers):
    """Run verify with a user message, answering each interrupt in order. Returns (prompts, final state)."""
    graph = make_verify_graph(fake_lookup, checkpointer=InMemorySaver())  # interrupts need a checkpointer
    cfg = {"configurable": {"thread_id": "t"}}

    async def run():
        prompts, answers_left = [], list(answers)
        await graph.ainvoke({"messages": [("user", first_message)]}, cfg)
        while (pending := (await graph.aget_state(cfg)).interrupts):
            prompts.append(pending[0].value)
            await graph.ainvoke(Command(resume=answers_left.pop(0)), cfg)
        return prompts, (await graph.aget_state(cfg)).values

    return asyncio.run(run())


def test_slots_already_in_message_skip_questions():
    prompts, state = drive("Where is my order 1007? Email is priya.nair@example.com", [])
    assert prompts == [] and state["verified"] and state["customer_id"] == "C002"


def test_one_interrupt_per_missing_slot():
    prompts, state = drive("Where is my order?", ["priya.nair@example.com", "my zip is 60601"])
    assert len(prompts) == 2 and "email" in prompts[0] and "ZIP" in prompts[1]
    assert state["customer_id"] == "C002"


def test_three_failed_attempts_then_gives_up():
    wrong = ["a@b.com", "1001"] * 3  # valid-looking, but don't match
    prompts, state = drive("Where is my order?", wrong)
    assert len(prompts) == 6 and "didn't match" in prompts[2]
    assert not state.get("verified") and not state.get("customer_id")
    assert "couldn't verify" in state["messages"][-1].text


def test_mcp_get_customer_needs_matching_proof(mcp_url, monkeypatch):
    monkeypatch.setenv("ORDERS_MCP_URL", mcp_url)

    async def run():
        return [
            await mcp_lookup("priya.nair@example.com", "1007", ""),  # own order -> ok
            await mcp_lookup("PRIYA.NAIR@example.com", "", "60601"),  # ZIP, email case-insensitive -> ok
            await mcp_lookup("priya.nair@example.com", "1001", ""),  # someone else's order -> no
            await mcp_lookup("nobody@example.com", "1007", ""),  # unknown email -> no
        ]

    ok1, ok2, bad1, bad2 = asyncio.run(run())
    assert ok1["id"] == ok2["id"] == "C002" and bad1 is None and bad2 is None


def test_digits_in_email_are_not_read_as_order_id():
    assert verify_mod._slots("kenji1015@example.com") == {"email": "kenji1015@example.com"}
