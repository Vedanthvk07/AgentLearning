from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from shopassist.config import get_model
from shopassist.tools import lookup_order

SYSTEM_PROMPT = "You are ShopAssist, a customer support agent for an online store. Use tools for order info; never guess."


def build_agent(model: BaseChatModel | None = None):
    # `model` is injectable so tests can pass a fake; real runs use get_model().
    # No checkpointer here: langgraph dev / platform supplies persistence itself.
    return create_agent(model or get_model(), tools=[lookup_order], system_prompt=SYSTEM_PROMPT)
