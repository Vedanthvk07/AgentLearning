import os

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from shopassist.agents.knowledge import IDK, Grade, Ranking, make_knowledge_graph
from shopassist.retrieval import HybridRetriever, build_index, chunk_policies

# ---------- offline ----------

def test_chunks_by_heading_with_metadata():
    docs = chunk_policies()
    assert len({d.metadata["policy"] for d in docs}) == 10
    returns = [d for d in docs if d.metadata["policy"] == "returns"]
    assert [d.metadata["section"] for d in returns] == ["Overview", "Non-returnable items", "Holiday returns"]
    assert returns[2].page_content.startswith("Returns Policy > Holiday returns\n")


class ScriptedFast:
    """Fake fast model: scripted structured outputs per schema, plus rewrite replies."""

    def __init__(self, grades):
        self.grades, self.rewrites = iter(grades), []

    def with_structured_output(self, schema):
        if schema is Ranking:
            return RunnableLambda(lambda _: Ranking(ids=[0]))
        return RunnableLambda(lambda _: Grade(relevant=next(self.grades)))

    def invoke(self, prompt):
        self.rewrites.append(prompt)
        return AIMessage("rewritten query")


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query, k):
        self.queries.append(query)
        return [Document(page_content="Shipping > x", metadata={"policy": "shipping"})]


def test_weak_retrieval_rewrites_once_then_says_idk():
    retriever, fast = FakeRetriever(), ScriptedFast(grades=[False, False])
    out = make_knowledge_graph(retriever, model=object(), fast_model=fast).invoke({"question": "gift wrap?"})
    assert retriever.queries == ["gift wrap?", "rewritten query"]  # retried exactly once
    assert out == {"answer": IDK, "sources": []}  # output_schema hides internal fields


# ---------- live LLM (needs OPENAI_API_KEY; ~1-2 cents per run) ----------

needs_key = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")


@pytest.fixture(scope="module")
def knowledge(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")  # isolated index, so tests don't touch data/chroma
    build_index(chunk_policies(), path)
    return make_knowledge_graph(HybridRetriever(path))


@needs_key
@pytest.mark.parametrize("question, policy, fact", [
    ("How many days do I have to return something?", "returns", "30"),
    ("How much does express shipping cost?", "shipping", "12.99"),
    ("My order arrived with a cracked case. How long do I have to report it?", "damaged_items", "7"),
    ("How many points do I need for a $5 reward?", "loyalty", "100"),
])
def test_answers_with_citation(knowledge, question, policy, fact):
    out = knowledge.invoke({"question": question})
    assert f"[{policy}]" in out["answer"] and fact in out["answer"], out["answer"]
    assert policy in out["sources"]


@needs_key
def test_unanswerable_question_says_idk(knowledge):
    out = knowledge.invoke({"question": "Do you offer gift wrapping for orders?"})
    assert "don't know" in out["answer"].lower(), out["answer"]
