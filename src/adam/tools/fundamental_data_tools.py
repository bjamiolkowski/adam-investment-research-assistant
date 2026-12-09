import os
from functools import lru_cache
from threading import Lock
from time import monotonic, sleep

import httpx

from adam.config import (
    SEC_EDGAR_TICKERS_URL,
    SEC_EDGAR_TIMEOUT,
)


_SEC_REQUEST_INTERVAL = 0.125
_SEC_REQUEST_LOCK = Lock()
_last_sec_request = 0.0


def _sec_get(url: str) -> httpx.Response:
    """Send a rate-limited HTTP GET request to SEC EDGAR."""
    global _last_sec_request

    user_agent = os.getenv("SEC_EDGAR_USER_AGENT")

    if not user_agent:
        raise ValueError("SEC_EDGAR_USER_AGENT is not configured.")

    headers = {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }

    with _SEC_REQUEST_LOCK:
        delay = _SEC_REQUEST_INTERVAL - (monotonic() - _last_sec_request)

        if delay > 0:
            sleep(delay)

        _last_sec_request = monotonic()

        response = httpx.get(
            url,
            headers=headers,
            timeout=SEC_EDGAR_TIMEOUT,
        )

    response.raise_for_status()
    return response


def _request_json(url: str) -> dict:
    """Retrieve a JSON document from SEC EDGAR."""
    return _sec_get(url).json()


@lru_cache(maxsize=1)
def _ticker_directory(time_bucket: int) -> dict:
    """Cache the SEC ticker directory for the given time bucket."""
    return _request_json(SEC_EDGAR_TICKERS_URL)


def _resolve_cik_from_ticker(ticker: str) -> str:
    """Resolve a stock ticker to a ten-digit SEC CIK."""
    ticker = ticker.strip().upper().replace(".", "-")

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    companies = _ticker_directory(int(monotonic() // 3600))

    for company in companies.values():
        if company["ticker"] == ticker:
            return str(company["cik_str"]).zfill(10)

    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR.")

