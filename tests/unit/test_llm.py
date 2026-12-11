"""Unit tests for language model initialization."""

from unittest.mock import Mock

import pytest

from adam import llm


@pytest.fixture
def mock_init_chat_model(monkeypatch):
    """Replace LangChain model initialization with a mock."""
    mock = Mock()
    monkeypatch.setattr(llm, "init_chat_model", mock)
    return mock


@pytest.mark.parametrize(
    ("provider", "model_name", "expected_kwargs"),
    [
        (
            "openai",
            "gpt-4.1-mini",
            {"temperature": 0.0},
        ),
        (
            "ollama",
            "qwen3:8b",
            {
                "temperature": 0.0,
                "base_url": "http://localhost:11434",
            },
        ),
        (
            "anthropic",
            "claude-haiku-4-5-20251001",
            {},
        ),
    ],
)
def test_create_chat_model(
    monkeypatch,
    mock_init_chat_model,
    provider,
    model_name,
    expected_kwargs,
):
    monkeypatch.setattr(llm, "DEFAULT_LLM_PROVIDER", provider)
    monkeypatch.setattr(llm, "LLM_MODEL", model_name)
    monkeypatch.setattr(llm, "LLM_TEMPERATURE", 0.0)
    monkeypatch.setattr(
        llm,
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    )

    result = llm.create_chat_model()

    mock_init_chat_model.assert_called_once_with(
        model=model_name,
        model_provider=provider,
        **expected_kwargs,
    )

    assert result is mock_init_chat_model.return_value


def test_custom_temperature(monkeypatch, mock_init_chat_model):
    monkeypatch.setattr(llm, "DEFAULT_LLM_PROVIDER", "openai")
    monkeypatch.setattr(llm, "LLM_MODEL", "gpt-4.1-mini")
    monkeypatch.setattr(llm, "LLM_TEMPERATURE", 0.5)

    llm.create_chat_model()

    mock_init_chat_model.assert_called_once_with(
        model="gpt-4.1-mini",
        model_provider="openai",
        temperature=0.5,
    )


def test_custom_ollama_base_url(
    monkeypatch,
    mock_init_chat_model,
):
    monkeypatch.setattr(llm, "DEFAULT_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "LLM_MODEL", "qwen3:8b")
    monkeypatch.setattr(llm, "LLM_TEMPERATURE", 0.0)
    monkeypatch.setattr(
        llm,
        "OLLAMA_BASE_URL",
        "http://localhost:8080",
    )

    llm.create_chat_model()

    mock_init_chat_model.assert_called_once_with(
        model="qwen3:8b",
        model_provider="ollama",
        temperature=0.0,
        base_url="http://localhost:8080",
    )


def test_initialization_error(mock_init_chat_model):
    mock_init_chat_model.side_effect = ValueError(
        "Invalid model configuration."
    )

    with pytest.raises(ValueError, match="Invalid model configuration"):
        llm.create_chat_model()