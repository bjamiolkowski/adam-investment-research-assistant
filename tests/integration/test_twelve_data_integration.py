"""Integration tests for Twelve Data market data tools."""

import os

import pytest

from adam.tools.market_data.market_data_tools import (
    get_market_quote,
    get_price_history,
    search_symbol,
    get_exchange_rate,
)


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_TWELVE_DATA_TESTS") != "1",
    reason="Live Twelve Data integration tests are disabled.",
)


def test_get_market_quote():
    result = get_market_quote.invoke({
        "symbol": "NVDA",
        "exchange": "NASDAQ",
    })

    assert result["symbol"] == "NVDA"
    assert result["currency"] == "USD"
    assert float(result["close"]) > 0


def test_get_price_history():
    result = get_price_history.invoke({
        "symbol": "AAPL",
        "interval": "1day",
        "outputsize": 5,
    })

    assert result["meta"]["symbol"] == "AAPL"

    observations = result["values"]

    assert len(observations) == 5

    for observation in observations:
        assert float(observation["open"]) > 0
        assert float(observation["high"]) >= float(observation["low"])
        assert float(observation["close"]) > 0
        assert float(observation["volume"]) >= 0


def test_search_symbol():
    result = search_symbol.invoke({
        "query": "AAPL",
        "outputsize": 10,
    })

    assert any(
        item["symbol"] == "AAPL"
        for item in result["data"]
    )


def test_get_exchange_rate():
    result = get_exchange_rate.invoke({
        "symbol": "USD/PLN",
    })

    assert result["symbol"] == "USD/PLN"
    assert float(result["rate"]) > 0