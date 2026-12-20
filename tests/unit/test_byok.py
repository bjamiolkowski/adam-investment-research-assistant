"""Public BYOK credential routing and fail-closed regression tests."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from unittest.mock import Mock

import pytest

from adam.config import ProviderCredentials, provider_api_key, use_provider_credentials
from adam.tools.market_data import twelve_data_client


def test_public_credentials_never_fall_back_to_owner(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "owner-openai")
    monkeypatch.setenv("TWELVE_DATA_API_KEY", "owner-twelve")
    with pytest.raises(RuntimeError):
        provider_api_key("OPENAI_API_KEY")
    with pytest.raises(RuntimeError):
        provider_api_key("TWELVE_DATA_API_KEY")
    one = ProviderCredentials("sk-session-one", "twelve-one")
    two = ProviderCredentials("sk-session-two", "twelve-two")
    assert one.openai not in repr(one)
    assert one.twelve_data not in repr(one)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with use_provider_credentials(one):
            a = pool.submit(copy_context().run, provider_api_key, "OPENAI_API_KEY")
            with use_provider_credentials(two):
                b = pool.submit(copy_context().run, provider_api_key, "OPENAI_API_KEY")
            assert provider_api_key("TWELVE_DATA_API_KEY") == one.twelve_data
        assert a.result() == one.openai
        assert b.result() == two.openai
        with pytest.raises(RuntimeError):
            pool.submit(provider_api_key, "OPENAI_API_KEY").result()
    with pytest.raises(RuntimeError):
        provider_api_key("OPENAI_API_KEY")


@pytest.mark.parametrize("openai,twelve", [("", "td"), ("sk", ""), ("sk\nkey", "td"), ("sk", "x y")])
def test_invalid_credentials(openai, twelve):
    with pytest.raises(ValueError):
        ProviderCredentials(openai, twelve)


def test_twelve_data_session_header(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("TWELVE_DATA_API_KEY", "owner-secret")
    response = Mock()
    response.json.return_value = {"close": "12"}
    get = Mock(return_value=response)
    monkeypatch.setattr(twelve_data_client.httpx, "get", get)
    for key in ("first-key", "second-key"):
        with use_provider_credentials(ProviderCredentials("sk-test", key)):
            assert twelve_data_client.request("quote", symbol="TEST") == {"close": "12"}
        assert get.call_args.kwargs["headers"] == {"Authorization": f"apikey {key}"}
        assert key not in str(get.call_args.kwargs["params"])
    with pytest.raises(RuntimeError):
        twelve_data_client.request("quote", symbol="TEST")


def test_openai_models_get_explicit_session_key(monkeypatch):
    from adam import llm
    from adam.rag import embeddings

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "owner-secret")
    chat = Mock()
    embed = Mock()
    monkeypatch.setattr(llm, "init_chat_model", chat)
    monkeypatch.setattr(embeddings, "OpenAIEmbeddings", embed)
    for key in ("sk-session-one", "sk-session-two"):
        with use_provider_credentials(ProviderCredentials(key, "test-td")):
            llm.create_chat_model()
            embeddings.create_embeddings()
        for factory in (chat, embed):
            assert factory.call_args.kwargs["api_key"] == key
            assert factory.call_args.kwargs["base_url"] == "https://api.openai.com/v1"
    with pytest.raises(RuntimeError):
        llm.create_chat_model()
    with pytest.raises(RuntimeError):
        embeddings.create_embeddings()
