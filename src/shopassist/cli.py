import argparse
import asyncio
import sys
import warnings

from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command

from shopassist.graph import make_graph, sqlite_checkpointer

# Nodes whose LLM tokens are user-facing (router/rerank/grade output is internal JSON).
# "generate" = knowledge answer, "model" = orders agent's LLM node inside create_agent.
STREAM_NODES = {"chatbot", "generate", "model"}

# Harmless noise from langchain-openai serializing structured-output responses.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")


async def run_turn(graph, graph_input, config, shown: list[str]) -> None:
    # `shown` = texts printed in earlier turns. Needed because when a step is interrupted,
    # nodes that finished in that step (e.g. knowledge, running in parallel with verify)
    # are reported again after the resume.
    printed = ""  # everything printed this turn
    # Two stream modes at once: "messages" = LLM tokens as they arrive (from nested
    # subgraphs/agents too), "updates" = each node's state write when it finishes.
    async for mode, data in graph.astream(graph_input, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, meta = data
            if isinstance(chunk, AIMessageChunk) and meta.get("langgraph_node") in STREAM_NODES and chunk.text:
                if not printed:
                    print("bot> ", end="")
                print(chunk.text, end="", flush=True)
                printed += chunk.text
        else:
            # Messages that weren't streamed token-by-token (verify, handoff, canned
            # "I don't know", orders' final copy) show up here; skip what we already printed.
            for update in data.values():
                for m in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                    if isinstance(m, AIMessage) and m.text and m.text not in printed + "".join(shown):
                        print(f"{chr(10) if printed else ''}bot> {m.text}", flush=True)
                        printed += m.text
    if printed:
        print()
        shown.append(printed)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with ShopAssist.")
    parser.add_argument("--thread", default="default", help="conversation id; reuse it to resume")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    checkpointer = await sqlite_checkpointer()
    graph = make_graph(checkpointer)
    config = {"configurable": {"thread_id": args.thread}}  # selects which saved conversation to use

    shown: list[str] = []
    print(f"ShopAssist (thread '{args.thread}'). Ctrl+C or 'quit' to exit.")
    try:
        while True:
            # If the thread is paused at an interrupt (e.g. verify asking for email),
            # show its question and resume with the answer instead of starting a new turn.
            pending = (await graph.aget_state(config)).interrupts
            prompt = f"\nbot> {pending[0].value}\nyou> " if pending else "\nyou> "
            try:
                text = (await asyncio.to_thread(input, prompt)).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"quit", "exit"}:
                break
            if not text:
                continue
            # Command(resume=...) feeds the answer to the paused interrupt() call.
            # Otherwise send only the NEW message; earlier turns come from the checkpoint.
            graph_input = Command(resume=text) if pending else {"messages": [{"role": "user", "content": text}]}
            await run_turn(graph, graph_input, config, shown)
    finally:
        await checkpointer.conn.close()


if __name__ == "__main__":
    asyncio.run(main())
