"""LangChain tools for retrieving financial market data."""

from typing import Literal

from langchain_core.tools import tool

from adam.tools.market_data.twelve_data_client import request


PriceInterval = Literal[
    "1min",
    "5min",
    "15min",
    "30min",
    "45min",
    "1h",
    "2h",
    "4h",
    "8h",
    "1day",
    "1week",
    "1month",
]


def _normalize_symbol(symbol: str) -> str:
    """Normalize and validate a single financial instrument symbol."""
    symbol = symbol.strip().upper()

    if not symbol:
        raise ValueError("Symbol cannot be empty.")

    if "," in symbol:
        raise ValueError("Only one financial instrument is supported.")

    return symbol


@tool
def get_market_quote(
    symbol: str,
    exchange: str | None = None,
) -> dict:
    """Retrieve the latest available market quote for an instrument.

    Use this tool to obtain the current or most recently available
    quoted price, trading currency, exchange, price changes, and
    other market information.

    Quote availability and freshness depend on the exchange and
    the Twelve Data subscription plan.

    Args:
        symbol: Financial instrument symbol, such as NVDA or AAPL.
        exchange: Optional exchange name, such as NASDAQ or NYSE.

    Returns:
        Market quote and associated instrument metadata.
    """
    return request(
        "quote",
        symbol=_normalize_symbol(symbol),
        exchange=exchange,
    )


@tool
def get_price_history(
    symbol: str,
    interval: PriceInterval = "1day",
    outputsize: int = 30,
    exchange: str | None = None,
) -> dict:
    """Retrieve historical OHLCV data for a financial instrument.

    Use this tool to examine historical prices, price movements,
    and trading volume when available.

    Args:
        symbol: Financial instrument symbol, such as NVDA or AAPL.
        interval: Time interval between consecutive observations.
        outputsize: Maximum number of observations, from 1 to 5000.
        exchange: Optional exchange name used to identify the instrument.

    Returns:
        Instrument metadata and historical price observations.
    """
    if not 1 <= outputsize <= 5000:
        raise ValueError("Output size must be between 1 and 5000.")

    return request(
        "time_series",
        symbol=_normalize_symbol(symbol),
        interval=interval,
        outputsize=outputsize,
        exchange=exchange,
    )


@tool
def search_symbol(
    query: str,
    outputsize: int = 10,
) -> dict:
    """Search for financial instruments by name or ticker symbol.

    Use this tool when an instrument's exact symbol or listing
    exchange is unknown.

    Args:
        query: Company name or financial instrument symbol.
        outputsize: Maximum number of matches, from 1 to 120.

    Returns:
        Matching instruments with their symbols, exchanges,
        currencies, countries, and instrument types.
    """
    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= outputsize <= 120:
        raise ValueError("Output size must be between 1 and 120.")

    return request(
        "symbol_search",
        symbol=query,
        outputsize=outputsize,
    )


@tool
def get_exchange_rate(symbol: str) -> dict:
    """Retrieve the latest available exchange rate for a currency pair.

    Use this tool when financial values or market prices need
    to be converted between currencies.

    Args:
        symbol: Currency pair in BASE/QUOTE format, such as
            USD/PLN or EUR/USD.

    Returns:
        Exchange rate and associated currency pair information.
    """
    symbol = _normalize_symbol(symbol)
    currencies = symbol.split("/")

    if len(currencies) != 2 or not all(currencies):
        raise ValueError("Currency pair must use BASE/QUOTE format.")

    return request(
        "exchange_rate",
        symbol=symbol,
    )