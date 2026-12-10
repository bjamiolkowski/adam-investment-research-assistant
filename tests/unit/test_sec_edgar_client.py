"""Unit tests for the SEC EDGAR client."""

import pytest

from adam.tools.fundamental_data import sec_edgar_client


@pytest.fixture
def ticker_directory(monkeypatch):
    companies = {
        "0": {"ticker": "NVDA", "cik_str": 1045810},
        "1": {"ticker": "BRK-B", "cik_str": 1067983},
    }

    monkeypatch.setattr(
        sec_edgar_client,
        "_ticker_directory",
        lambda time_bucket: companies,
    )


@pytest.mark.parametrize(
    ("ticker", "expected_cik"),
    [
        ("NVDA", "0001045810"),
        (" nvda ", "0001045810"),
        ("BRK.B", "0001067983"),
        ("BRK-B", "0001067983"),
    ],
)
def test_resolve_cik(ticker_directory, ticker, expected_cik):
    assert (
        sec_edgar_client._resolve_cik_from_ticker(ticker)
        == expected_cik
    )


def test_unknown_ticker(ticker_directory):
    with pytest.raises(ValueError, match="not found"):
        sec_edgar_client._resolve_cik_from_ticker("UNKNOWN")


def test_empty_ticker(ticker_directory):
    with pytest.raises(ValueError, match="cannot be empty"):
        sec_edgar_client._resolve_cik_from_ticker(" ")


def test_missing_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)

    with pytest.raises(ValueError, match="SEC_EDGAR_USER_AGENT"):
        sec_edgar_client._sec_get("https://data.sec.gov")


def test_company_facts_cache(monkeypatch):
    requests = []

    def mock_request(url):
        requests.append(url)
        return {"entityName": "NVIDIA CORP"}

    monkeypatch.setattr(
        sec_edgar_client,
        "_request_json",
        mock_request,
    )

    cache = sec_edgar_client._cached_company_facts
    cache.cache_clear()

    try:
        first = cache("0001045810", 1)
        second = cache("0001045810", 1)

        assert first == second
        assert len(requests) == 1

        cache("0001045810", 2)

        assert len(requests) == 2
    finally:
        cache.cache_clear()