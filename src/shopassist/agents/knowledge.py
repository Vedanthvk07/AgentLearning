"""Knowledge subgraph: answers policy questions from data/policies with citations.

retrieve (hybrid, k=8) -> rerank (LLM, top 3) -> grade
    grade relevant            -> generate (cited answer)
    grade weak, not retried   -> rewrite -> retrieve   (one retry only)
    grade weak, retried       -> generate (says it doesn't know)
"""

from functools import cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from shopassist.config import get_model
from shopassist.retrieval import HybridRetriever

MAX_RETRIES = 1
IDK = "I don't know. Our store policies don't cover that, so I can't answer reliably."


class KnowledgeInput(TypedDict):
    question: str


class KnowledgeOutput(TypedDict):
    answer: str
    sources: list[str]  # policy names cited, e.g. ["returns"]


class KnowledgeState(KnowledgeInput, KnowledgeOutput, total=False):
    # Internal working fields. input_schema/output_schema below hide these from
    # callers: they pass {"question"} and get back only {"answer", "sources"}.
    query: str  # what we actually search with; starts as question, may be rewritten
    candidates: list[Document]  # k=8 from hybrid search
    docs: list[Document]  # top 3 after rerank
    relevant: bool
    retries: int


class Ranking(BaseModel):
    ids: list[int] = Field(description="Numbers of the 3 most relevant excerpts, best first")


class Grade(BaseModel):
    relevant: bool = Field(description="True if the excerpts contain the information needed to answer")


def _numbered(docs: list[Document]) -> str:
    return "\n\n".join(f"({i}) [{d.metadata['policy']}] {d.page_content}" for i, d in enumerate(docs))


@cache
def _default_retriever() -> HybridRetriever:
    # Built lazily on first use, so importing this module (e.g. langgraph dev
    # loading all graphs) doesn't fail before the index exists.
    return HybridRetriever()


def make_knowledge_graph(retriever=None, model: BaseChatModel | None = None, fast_model: BaseChatModel | None = None):
    model = model or get_model()
    fast = fast_model or get_model(fast=True)  # rerank/grade/rewrite are simple: use the cheap model

    def retrieve(state: KnowledgeState) -> dict:
        query = state.get("query") or state["question"]
        return {"query": query, "candidates": (retriever or _default_retriever()).invoke(query, k=8)}

    def rerank(state: KnowledgeState) -> dict:
        # Hybrid search is fast but coarse; an LLM reading the actual text picks the
        # best 3 much more precisely. Fewer, better chunks = shorter, cleaner prompt.
        cands = state["candidates"]
        ranking = fast.with_structured_output(Ranking).invoke(
            f"Question: {state['question']}\n\nExcerpts:\n{_numbered(cands)}\n\n"
            "Pick the 3 excerpts most useful for answering the question."
        )
        picked = list(dict.fromkeys(i for i in ranking.ids if 0 <= i < len(cands)))[:3]
        return {"docs": [cands[i] for i in picked] or cands[:3]}  # fall back if LLM returned junk

    def grade(state: KnowledgeState) -> dict:
        # Grade against the ORIGINAL question, even after a rewrite.
        g = fast.with_structured_output(Grade).invoke(
            f"Question: {state['question']}\n\nExcerpts:\n{_numbered(state['docs'])}\n\n"
            "Do these excerpts contain the information needed to answer the question?"
        )
        return {"relevant": g.relevant}

    def route(state: KnowledgeState) -> str:
        # Conditional edge: returns the name of the next node.
        if state["relevant"] or state.get("retries", 0) >= MAX_RETRIES:
            return "generate"
        return "rewrite"

    def rewrite(state: KnowledgeState) -> dict:
        msg = fast.invoke(
            "Rewrite this customer question as a short search query for an online store's "
            f"policy documents. Reply with the query only.\n\nQuestion: {state['question']}"
        )
        return {"query": msg.text.strip(), "retries": state.get("retries", 0) + 1}

    def generate(state: KnowledgeState) -> dict:
        if not state["relevant"]:
            return {"answer": IDK, "sources": []}  # no LLM call: never answer from weak context
        docs = state["docs"]
        msg = model.invoke(
            "Answer the customer's question using only these policy excerpts. "
            "Cite the policy name in brackets, e.g. [returns], after each fact. "
            "If the excerpts don't answer it, say you don't know.\n\n"
            f"Excerpts:\n{_numbered(docs)}\n\nQuestion: {state['question']}"
        )
        return {"answer": msg.text, "sources": sorted({d.metadata["policy"] for d in docs})}

    builder = StateGraph(KnowledgeState, input_schema=KnowledgeInput, output_schema=KnowledgeOutput)
    for fn in (retrieve, rerank, grade, rewrite, generate):
        builder.add_node(fn.__name__, fn)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "rerank")
    builder.add_edge("rerank", "grade")
    builder.add_conditional_edges("grade", route, ["generate", "rewrite"])
    builder.add_edge("rewrite", "retrieve")  # the retry loop
    builder.add_edge("generate", END)
    # SUBGRAPH: a compiled graph is itself a Runnable, so a parent graph can use it
    # as a node. Since its schema differs from the parent's State, the parent will
    # call it from a wrapper node that maps messages -> question and answer -> messages.
    return builder.compile()


graph = make_knowledge_graph()  # exposed to langgraph dev as "knowledge"
