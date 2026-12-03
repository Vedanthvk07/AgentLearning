# ShopAssist
Learning project: LangGraph CX support agent. I am revising concepts, so explain non-obvious code in short comments.
- Python 3.12, uv, LangGraph 1.2, LangChain 1.x. Use current APIs (create_agent, interrupt, Command); no langgraph-supervisor, no create_react_agent.
- Model only via shopassist.config.get_model().
- Prompts: short, only necessary instructions.
- Small steps. After each change: run tests, show how to try it in langgraph dev.
- Never invent library APIs; check installed package source if unsure.
