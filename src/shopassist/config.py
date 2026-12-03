import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

load_dotenv()  # pulls OPENAI_API_KEY (and optional SHOPASSIST_MODEL) from .env


def get_model() -> BaseChatModel:
    """Single place the app gets its chat model from."""
    # "provider:model" string lets init_chat_model pick the right integration class.
    return init_chat_model(os.getenv("SHOPASSIST_MODEL", "openai:gpt-5-mini"))
