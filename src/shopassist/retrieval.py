"""Policy chunking, indexing (Chroma) and hybrid retrieval (BM25 + vectors)."""

import re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from shopassist.config import get_embeddings

ROOT = Path(__file__).resolve().parents[2]  # src/shopassist/retrieval.py -> project root
POLICY_DIR = ROOT / "data" / "policies"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "policies"


def chunk_policy(path: Path) -> list[Document]:
    """One chunk per '## ' section; text before the first '## ' becomes 'Overview'."""
    title, sections, current = path.stem, {"Overview": []}, "Overview"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        else:
            sections[current].append(line)

    docs = []
    for section, lines in sections.items():
        body = "\n".join(lines).strip()
        if not body:
            continue
        # Prefixing title + section gives both BM25 and embeddings context the body
        # alone lacks (e.g. "Holiday returns" means nothing without "Returns Policy").
        docs.append(Document(
            page_content=f"{title} > {section}\n{body}",
            metadata={"policy": path.stem, "title": title, "section": section, "source": path.name},
        ))
    return docs


def chunk_policies(policy_dir: Path = POLICY_DIR) -> list[Document]:
    return [d for p in sorted(policy_dir.glob("*.md")) for d in chunk_policy(p)]


def _client(path: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def build_index(docs: list[Document], path: Path = CHROMA_DIR, embeddings: Embeddings | None = None) -> int:
    """(Re)create the Chroma collection from scratch. Returns number of chunks stored."""
    embeddings = embeddings or get_embeddings()
    client = _client(path)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)  # full rebuild keeps ids/content in sync
    # embedding_function=None: we pass OpenAI vectors ourselves, so Chroma never
    # loads (or downloads) its default local embedding model.
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    texts = [d.page_content for d in docs]
    col.add(
        ids=[f"{d.metadata['policy']}#{i}" for i, d in enumerate(docs)],
        documents=texts,
        metadatas=[d.metadata for d in docs],
        embeddings=embeddings.embed_documents(texts),
    )
    return len(docs)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Keyword (BM25) + semantic (vector) search, merged with Reciprocal Rank Fusion."""

    def __init__(self, path: Path = CHROMA_DIR, embeddings: Embeddings | None = None):
        try:
            self.col = _client(path).get_collection(COLLECTION, embedding_function=None)
        except Exception as e:
            raise RuntimeError("Policy index not found. Run: uv run python scripts/ingest.py") from e
        self.embeddings = embeddings or get_embeddings()
        # BM25 is built in memory from what's in Chroma, so ingest is the one source of truth.
        data = self.col.get()
        self.ids = data["ids"]
        self.docs = {i: Document(page_content=t, metadata=m)
                     for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
        self.bm25 = BM25Okapi([_tokenize(self.docs[i].page_content) for i in self.ids])

    def invoke(self, query: str, k: int = 8) -> list[Document]:
        scores = self.bm25.get_scores(_tokenize(query))
        bm25_ranked = [self.ids[i] for i in sorted(range(len(scores)), key=lambda i: -scores[i])][:k]
        vec = self.col.query(query_embeddings=[self.embeddings.embed_query(query)], n_results=k)
        vector_ranked = vec["ids"][0]

        # RRF: score = sum of 1/(60 + rank) over both lists. Uses only ranks, so BM25
        # scores and cosine distances (different scales) never need normalising.
        # A chunk ranked well by both methods beats one ranked first by just one.
        fused: dict[str, float] = {}
        for ranked in (bm25_ranked, vector_ranked):
            for rank, doc_id in enumerate(ranked):
                fused[doc_id] = fused.get(doc_id, 0) + 1 / (60 + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.docs[i] for i in top]
