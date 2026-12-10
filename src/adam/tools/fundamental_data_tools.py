import os
from datetime import date
from functools import lru_cache
from threading import Lock
from time import monotonic, sleep

import httpx

from adam.config import (
    SEC_EDGAR_BASE_URL,
    SEC_EDGAR_TICKERS_URL,
    SEC_EDGAR_TIMEOUT,
)

# SEC allows up to 10 requests per second.
# Limit requests to 8 per second to maintain a safety margin.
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

    # Serialize requests to enforce the rate limit across threads.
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

    # SEC uses hyphens for share-class tickers.
    ticker = ticker.strip().upper().replace(".", "-")

    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    
    # Refresh the ticker directory when a new hourly time bucket begins.
    companies = _ticker_directory(int(monotonic() // 3600))

    for company in companies.values():
        if company["ticker"] == ticker:
            return str(company["cik_str"]).zfill(10)

    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR.")


@lru_cache(maxsize=32)
def _cached_company_facts(cik: str, time_bucket: int) -> dict:
    """Cache XBRL company facts for the given time bucket."""
    url = f"{SEC_EDGAR_BASE_URL}/api/xbrl/companyfacts/CIK{cik}.json"
    return _request_json(url)


def _get_company_facts(ticker: str) -> dict:
    """Retrieve XBRL financial facts for a given company."""
    cik = _resolve_cik_from_ticker(ticker)

    # Reuse company facts within five-minute time buckets.
    return _cached_company_facts(cik, int(monotonic() // 300))


def _extract_financial_fact(
    company_facts: dict,
    tag: str,
    unit: str = "USD",
    taxonomy: str = "us-gaap",
) -> list[dict]:
    """Extract financial observations for a given XBRL concept."""
    facts = company_facts.get("facts", {})
    taxonomy_data = facts.get(taxonomy, {})
    tag_data = taxonomy_data.get(tag, {})
    units = tag_data.get("units", {})

    return units.get(unit, [])


def _deduplicate_financial_observations(
    observations: list[dict],
) -> list[dict]:
    """Keep the latest filed observation for each financial period."""
    unique_observations = {}

    for observation in observations:
        key = (observation.get("start"), observation["end"])

        # Prefer the most recently filed value to account for restatements.
        if (
            key not in unique_observations
            or observation.get("filed", "") > unique_observations[key].get("filed", "")
        ):
            unique_observations[key] = observation

    return list(unique_observations.values())


def _filter_financial_observations(
    observations: list[dict],
    period: str = "annual",
    limit: int = 10,
    period_ends: set[str] | None = None,
) -> list[dict]:
    """Filter and deduplicate financial observations by reporting period."""
    if period not in {"annual", "quarterly"}:
        raise ValueError(f"Unsupported reporting period: {period}")

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    # Allow for variations in fiscal year and quarter lengths.
    if period == "annual":
        allowed_forms = {"10-K", "10-K/A"}
        min_days, max_days = 350, 380
    else:
        allowed_forms = {"10-Q", "10-Q/A"}
        min_days, max_days = 80, 100

    if period_ends is not None:
        allowed_forms = {"10-K", "10-K/A", "10-Q", "10-Q/A"}

    period_observations = []

    for observation in observations:
        if observation.get("form") not in allowed_forms:
            continue

        if not observation.get("end"):
            continue

        if period_ends is not None and observation["end"] not in period_ends:
            continue

        # Align point-in-time balance sheet facts with selected reporting dates.
        if not observation.get("start"):
            if (
                period_ends is not None
                and observation["end"] in period_ends
            ):
                period_observations.append(observation)

            continue

        start = date.fromisoformat(observation["start"])
        end = date.fromisoformat(observation["end"])

        duration = (end - start).days + 1

        if min_days <= duration <= max_days:
            period_observations.append(observation)

    unique_observations = _deduplicate_financial_observations(
        period_observations
    )

    sorted_observations = sorted(
        unique_observations,
        key=lambda observation: observation["end"],
    )

    return sorted_observations[-limit:]