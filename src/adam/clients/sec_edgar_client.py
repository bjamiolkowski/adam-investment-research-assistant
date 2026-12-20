"""Client for retrieving financial data and filings from SEC EDGAR."""

import os
import re
from functools import lru_cache
from adam.config import public_demo_enabled
from threading import Lock
from time import monotonic, sleep

import httpx

from adam.config import (
    SEC_EDGAR_ARCHIVES_URL,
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
    """Send a rate-limited HTTP GET request to SEC EDGAR.

    Identifies the client using the configured User-Agent and
    serializes requests across threads to enforce a conservative
    per-process request rate limit.

    Args:
        url: SEC EDGAR endpoint URL.

    Returns:
        Successful HTTP response.

    Raises:
        ValueError: If the SEC User-Agent is not configured.
        httpx.RequestError: If the HTTP request fails.
        httpx.HTTPStatusError: If the response status is unsuccessful.
    """
    global _last_sec_request

    user_agent = os.getenv("SEC_EDGAR_USER_AGENT")

    if not user_agent:
        raise ValueError("SEC_EDGAR_USER_AGENT is not configured.")

    headers = {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }

    with _SEC_REQUEST_LOCK:
        delay = _SEC_REQUEST_INTERVAL - (
            monotonic() - _last_sec_request
        )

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
    """Retrieve and decode a JSON document from SEC EDGAR."""
    return _sec_get(url).json()


def _validate_cik(cik: str) -> None:
    """Validate a zero-padded SEC company identifier."""
    if not re.fullmatch(r"[0-9]{10}", cik):
        raise ValueError("CIK must contain exactly ten digits.")


@lru_cache(maxsize=1)
def _ticker_directory(time_bucket: int) -> dict:
    """Retrieve and cache the SEC company ticker directory.

    The directory maps publicly listed stock tickers to their
    corresponding company identifiers (CIKs). The time bucket
    serves as a cache key and enables hourly refreshes.
    """
    return _request_json(SEC_EDGAR_TICKERS_URL)


def resolve_cik_from_ticker(ticker: str) -> str:
    """Resolve a stock ticker to a ten-digit SEC company identifier.

    Normalizes the ticker to match SEC naming conventions and
    searches the cached company directory.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Zero-padded ten-digit Central Index Key (CIK).

    Raises:
        ValueError: If the ticker is empty or not found.
    """
    ticker = ticker.strip().upper().replace(".", "-")

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    companies = _ticker_directory(int(monotonic() // 3600))

    for company in companies.values():
        if company["ticker"] == ticker:
            return str(company["cik_str"]).zfill(10)

    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR.")


@lru_cache(maxsize=2 if public_demo_enabled() else 32)
def _cached_company_facts(cik: str, time_bucket: int) -> dict:
    """Retrieve and cache XBRL company facts for a given CIK.

    The time bucket serves as part of the cache key, allowing
    financial data to be refreshed in five-minute intervals
    while avoiding redundant API requests.
    """
    url = f"{SEC_EDGAR_BASE_URL}/api/xbrl/companyfacts/CIK{cik}.json"
    return _request_json(url)


def get_company_facts(ticker: str) -> dict:
    """Retrieve structured XBRL financial data for a company.

    Resolves the stock ticker to a SEC company identifier and
    retrieves historical financial observations from the Company
    Facts API. Cached data is reused within five-minute time
    buckets.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        SEC Company Facts document containing company metadata,
        XBRL concepts, reporting units, and financial observations.
    """
    cik = resolve_cik_from_ticker(ticker)

    return _cached_company_facts(cik, int(monotonic() // 300))


def get_company_submissions(cik: str) -> dict:
    """Retrieve company metadata and SEC filing history.

    Args:
        cik: Zero-padded ten-digit SEC company identifier.

    Returns:
        Company submissions document containing metadata,
        recent filings, and references to historical filing files.

    Raises:
        ValueError: If the CIK is invalid.
    """
    _validate_cik(cik)

    url = f"{SEC_EDGAR_BASE_URL}/submissions/CIK{cik}.json"

    return _request_json(url)


def get_submission_history(cik: str, filename: str) -> dict:
    """Retrieve an additional historical SEC submissions file.

    Args:
        cik: Zero-padded ten-digit SEC company identifier.
        filename: Historical filename referenced in company submissions.

    Returns:
        Historical filing records.

    Raises:
        ValueError: If the CIK or filename is invalid.
    """
    _validate_cik(cik)

    pattern = rf"CIK{cik}-submissions-[0-9]+\.json"

    if not re.fullmatch(pattern, filename):
        raise ValueError("Invalid SEC submissions filename.")

    url = f"{SEC_EDGAR_BASE_URL}/submissions/{filename}"

    return _request_json(url)


def download_filing(
    cik: str,
    accession_number: str,
    primary_document: str,
) -> tuple[str, bytes]:
    """Download the primary HTML document of an SEC filing.

    Args:
        cik: Zero-padded ten-digit SEC company identifier.
        accession_number: SEC filing accession number.
        primary_document: Primary HTML document filename.

    Returns:
        Tuple containing the source URL and original document bytes.

    Raises:
        ValueError: If the filing identifiers are invalid or the
            primary document is not a supported HTML filename.
    """
    _validate_cik(cik)

    if not re.fullmatch(
        r"[0-9]{10}-[0-9]{2}-[0-9]{6}",
        accession_number,
    ):
        raise ValueError("Invalid SEC accession number.")

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*\.html?",
        primary_document,
        flags=re.IGNORECASE,
    ):
        raise ValueError("Invalid primary HTML document filename.")

    accession_path = accession_number.replace("-", "")

    url = (
        f"{SEC_EDGAR_ARCHIVES_URL}/{int(cik)}/"
        f"{accession_path}/{primary_document}"
    )

    response = _sec_get(url)

    return url, response.content