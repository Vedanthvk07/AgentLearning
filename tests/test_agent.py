from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from shopassist.agent import build_agent


class FakeToolModel(GenericFakeChatModel):
    # create_agent calls bind_tools(); the base fake doesn't implement it, so no-op.
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_calls_lookup_order_then_answers():
    # Scripted replies: first a tool call, then a final answer after seeing the result.
    model = FakeToolModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "lookup_order", "args": {"order_id": "1001"}, "id": "call_1"}]),
        AIMessage(content="Your Wireless Mouse has shipped."),
    ]))
    result = build_agent(model).invoke({"messages": [{"role": "user", "content": "Where is order 1001?"}]})

    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "shipped" in tool_msg.content
    assert result["messages"][-1].content == "Your Wireless Mouse has shipped."
