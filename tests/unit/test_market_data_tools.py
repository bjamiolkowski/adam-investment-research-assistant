"""Unit tests for the Twelve Data client and market data tools."""

import httpx
import pytest

from adam.tools.market_data import (
    market_data_tools,
    twelve_data_client,
)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("TWELVE_DATA_API_KEY", raising=False)

    with pytest.raises(ValueError, match="TWELVE_DATA_API_KEY"):
        twelve_data_client.request("quote", symbol="NVDA")


@pytest.fixture
def mock_http(monkeypatch):
    monkeypatch.setenv("TWELVE_DATA_API_KEY", "test-key")

    def configure(payload, status_code=200):
        calls = []

        def mock_get(**kwargs):
            calls.append(kwargs)

            return httpx.Response(
                status_code,
                json=payload,
                request=httpx.Request("GET", kwargs["url"]),
            )

        monkeypatch.setattr(
            twelve_data_client.httpx,
            "get",
            mock_get,
        )

        return calls

    return configure


def test_successful_request(mock_http):
    calls = mock_http({"close": "150.00"})

    result = twelve_data_client.request(
        "quote",
        symbol="NVDA",
        exchange=None,
    )

    assert result == {"close": "150.00"}
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/quote")
    assert calls[0]["params"] == {"symbol": "NVDA"}
    assert calls[0]["headers"]["Authorization"] == "apikey test-key"


def test_api_error(mock_http):
    mock_http({
        "status": "error",
        "message": "Invalid symbol.",
    })

    with pytest.raises(RuntimeError, match="Invalid symbol"):
        twelve_data_client.request("quote", symbol="UNKNOWN")


def test_http_error(mock_http):
    mock_http({"message": "Too many requests."}, status_code=429)

    with pytest.raises(httpx.HTTPStatusError):
        twelve_data_client.request("quote", symbol="NVDA")


def test_invalid_response_format(mock_http):
    mock_http(["unexpected", "response"])

    with pytest.raises(ValueError, match="Unexpected"):
        twelve_data_client.request("quote", symbol="NVDA")


@pytest.fixture
def mock_request(monkeypatch):
    calls = []

    def request(endpoint, **params):
        calls.append((endpoint, params))
        return {"status": "ok"}

    monkeypatch.setattr(market_data_tools, "request", request)

    return calls


def test_get_market_quote(mock_request):
    result = market_data_tools.get_market_quote.invoke({
        "symbol": " nvda ",
        "exchange": "NASDAQ",
    })

    assert result == {"status": "ok"}

    assert mock_request == [
        ("quote", {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
        }),
    ]


def test_get_price_history(mock_request):
    market_data_tools.get_price_history.invoke({
        "symbol": "AAPL",
        "interval": "1week",
        "outputsize": 20,
    })

    assert mock_request == [
        ("time_series", {
            "symbol": "AAPL",
            "interval": "1week",
            "outputsize": 20,
            "exchange": None,
        }),
    ]


def test_search_symbol(mock_request):
    market_data_tools.search_symbol.invoke({
        "query": " NVIDIA ",
    })

    assert mock_request == [
        ("symbol_search", {
            "symbol": "NVIDIA",
            "outputsize": 10,
        }),
    ]


def test_get_exchange_rate(mock_request):
    market_data_tools.get_exchange_rate.invoke({
        "symbol": "usd/pln",
    })

    assert mock_request == [
        ("exchange_rate", {"symbol": "USD/PLN"}),
    ]


@pytest.mark.parametrize("symbol", ["", " ", "NVDA,AAPL"])
def test_invalid_market_symbol(mock_request, symbol):
    with pytest.raises(ValueError):
        market_data_tools.get_market_quote.invoke({
            "symbol": symbol,
        })

    assert not mock_request


@pytest.mark.parametrize("outputsize", [0, -1, 5001])
def test_invalid_history_outputsize(mock_request, outputsize):
    with pytest.raises(ValueError, match="Output size"):
        market_data_tools.get_price_history.invoke({
            "symbol": "NVDA",
            "outputsize": outputsize,
        })

    assert not mock_request


def test_invalid_interval(mock_request):
    with pytest.raises(ValueError):
        market_data_tools.get_price_history.invoke({
            "symbol": "NVDA",
            "interval": "invalid",
        })

    assert not mock_request


@pytest.mark.parametrize("outputsize", [0, -1, 121])
def test_invalid_search_outputsize(mock_request, outputsize):
    with pytest.raises(ValueError, match="Output size"):
        market_data_tools.search_symbol.invoke({
            "query": "NVIDIA",
            "outputsize": outputsize,
        })

    assert not mock_request


def test_empty_search_query(mock_request):
    with pytest.raises(ValueError, match="Search query"):
        market_data_tools.search_symbol.invoke({
            "query": " ",
        })

    assert not mock_request


@pytest.mark.parametrize("symbol", ["USD", "USD/", "/PLN"])
def test_invalid_currency_pair(mock_request, symbol):
    with pytest.raises(ValueError, match="Currency pair"):
        market_data_tools.get_exchange_rate.invoke({
            "symbol": symbol,
        })

    assert not mock_request