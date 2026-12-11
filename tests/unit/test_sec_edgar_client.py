"""Unit tests for the SEC EDGAR client."""

import pytest
from unittest.mock import Mock

from adam.clients import sec_edgar_client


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
        sec_edgar_client.resolve_cik_from_ticker(ticker)
        == expected_cik
    )


def test_unknown_ticker(ticker_directory):
    with pytest.raises(ValueError, match="not found"):
        sec_edgar_client.resolve_cik_from_ticker("UNKNOWN")


def test_empty_ticker(ticker_directory):
    with pytest.raises(ValueError, match="cannot be empty"):
        sec_edgar_client.resolve_cik_from_ticker(" ")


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


def test_get_company_submissions(monkeypatch):
    payload = {
        "name": "NVIDIA CORP",
        "filings": {"recent": {}, "files": []},
    }

    mock_request = Mock(return_value=payload)

    monkeypatch.setattr(
        sec_edgar_client,
        "_request_json",
        mock_request,
    )

    result = sec_edgar_client.get_company_submissions(
        "0001045810"
    )

    assert result == payload

    mock_request.assert_called_once_with(
        "https://data.sec.gov/submissions/CIK0001045810.json"
    )


def test_get_submission_history(monkeypatch):
    filename = "CIK0001045810-submissions-001.json"
    payload = {"accessionNumber": ["0001045810-20-000001"]}

    mock_request = Mock(return_value=payload)

    monkeypatch.setattr(
        sec_edgar_client,
        "_request_json",
        mock_request,
    )

    result = sec_edgar_client.get_submission_history(
        "0001045810",
        filename,
    )

    assert result == payload

    mock_request.assert_called_once_with(
        f"https://data.sec.gov/submissions/{filename}"
    )


def test_download_filing(monkeypatch):
    content = b"<html><body>Annual report</body></html>"

    mock_get = Mock(
        return_value=Mock(content=content)
    )

    monkeypatch.setattr(
        sec_edgar_client,
        "_sec_get",
        mock_get,
    )

    url, document = sec_edgar_client.download_filing(
        cik="0001045810",
        accession_number="0001045810-26-000001",
        primary_document="nvda-20260125.htm",
    )

    expected_url = (
        "https://www.sec.gov/Archives/edgar/data/"
        "1045810/000104581026000001/nvda-20260125.htm"
    )

    assert url == expected_url
    assert document == content

    mock_get.assert_called_once_with(expected_url)


@pytest.mark.parametrize(
    ("function", "args", "expected_error"),
    [
        (
            sec_edgar_client.get_company_submissions,
            ("123",),
            "CIK",
        ),
        (
            sec_edgar_client.get_submission_history,
            ("123", "history.json"),
            "CIK",
        ),
        (
            sec_edgar_client.download_filing,
            ("123", "0001045810-26-000001", "report.htm"),
            "CIK",
        ),
        (
            sec_edgar_client.get_submission_history,
            ("0001045810", "../history.json"),
            "Invalid SEC submissions filename",
        ),
        (
            sec_edgar_client.download_filing,
            ("0001045810", "invalid", "report.htm"),
            "Invalid SEC accession number",
        ),
        (
            sec_edgar_client.download_filing,
            ("0001045810", "0001045810-26-000001", "../report.htm"),
            "Invalid primary HTML document filename",
        ),
    ],
)
def test_invalid_filing_arguments(
    monkeypatch,
    function,
    args,
    expected_error,
):
    mock_get = Mock()

    monkeypatch.setattr(
        sec_edgar_client,
        "_sec_get",
        mock_get,
    )

    with pytest.raises(ValueError, match=expected_error):
        function(*args)

    mock_get.assert_not_called()