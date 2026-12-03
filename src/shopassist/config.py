import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()  # loads OPENAI_API_KEY, MODEL, FAST_MODEL, EMBED_MODEL from .env

# ChatOpenAI / OpenAIEmbeddings read OPENAI_API_KEY from the environment themselves.


def get_model(fast: bool = False) -> ChatOpenAI:
    """Chat model. fast=True gives a cheaper model for simple jobs (routing, grading)."""
    if fast:
        return ChatOpenAI(model=os.getenv("FAST_MODEL", "gpt-5-nano"))
    return ChatOpenAI(model=os.getenv("MODEL", "gpt-5-mini"))


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding model for the policy vector store."""
    return OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
