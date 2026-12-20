"""Language model initialization for ADAM."""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from adam.config import (
    DEFAULT_LLM_PROVIDER,
    LLM_MODEL,
    LLM_TEMPERATURE,
    OLLAMA_BASE_URL,
    public_demo_enabled,
    provider_api_key,
)


def create_chat_model() -> BaseChatModel:
    """Initialize a chat model using the application configuration.

    Supports OpenAI, Ollama, and Anthropic through LangChain's
    unified chat model interface.

    Returns:
        Configured chat model instance.
    """
    if public_demo_enabled():
        return init_chat_model(
            model=LLM_MODEL, model_provider="openai",
            temperature=LLM_TEMPERATURE,
            api_key=provider_api_key("OPENAI_API_KEY"),
            base_url="https://api.openai.com/v1",
        )

    model_kwargs: dict[str, Any] = {}

    if DEFAULT_LLM_PROVIDER == "ollama":
        model_kwargs["base_url"] = OLLAMA_BASE_URL

    if DEFAULT_LLM_PROVIDER != "anthropic":
        model_kwargs["temperature"] = LLM_TEMPERATURE

    return init_chat_model(
        model=LLM_MODEL,
        model_provider=DEFAULT_LLM_PROVIDER,
        **model_kwargs,
    )