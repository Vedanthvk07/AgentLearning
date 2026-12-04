"""Chunk data/policies/*.md by heading and (re)build the Chroma index.

Usage: uv run python scripts/ingest.py
"""

from collections import Counter

from shopassist.retrieval import CHROMA_DIR, build_index, chunk_policies

if __name__ == "__main__":
    docs = chunk_policies()
    n = build_index(docs)
    print(f"Indexed {n} chunks into {CHROMA_DIR}")
    for policy, count in sorted(Counter(d.metadata["policy"] for d in docs).items()):
        print(f"  {policy}: {count}")
