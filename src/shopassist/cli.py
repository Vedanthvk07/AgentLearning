import argparse
import sys

from langchain_core.messages import AIMessageChunk

from shopassist.graph import make_graph, sqlite_checkpointer


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with ShopAssist.")
    parser.add_argument("--thread", default="default", help="conversation id; reuse it to resume")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    graph = make_graph(sqlite_checkpointer())
    # thread_id selects which saved conversation to load/extend.
    config = {"configurable": {"thread_id": args.thread}}

    print(f"ShopAssist (thread '{args.thread}'). Ctrl+C or 'quit' to exit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue

        print("bot> ", end="", flush=True)
        # Only the NEW message is sent; earlier turns come from the checkpoint.
        # stream_mode="messages" yields (token_chunk, metadata) for every LLM call
        # made inside any node, as the tokens arrive.
        for chunk, meta in graph.stream(
            {"messages": [{"role": "user", "content": text}]}, config, stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and meta["langgraph_node"] == "chatbot":
                print(chunk.text, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
