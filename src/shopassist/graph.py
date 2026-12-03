# Entry point for langgraph.json. Kept separate so importing build_agent in tests
# doesn't construct the real OpenAI model (which needs an API key).
from shopassist.agent import build_agent

graph = build_agent()
