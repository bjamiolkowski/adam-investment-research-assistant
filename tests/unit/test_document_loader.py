"""Unit tests for financial filing discovery and loading."""

from unittest.mock import Mock

import pytest

from adam.rag import document_loader


def _filing_records(*rows):
    """Create column-oriented SEC filing records."""
    return {
        "accessionNumber": [row[0] for row in rows],
        "form": [row[1] for row in rows],
        "reportDate": [row[2] for row in rows],
        "filingDate": [row[3] for row in rows],
        "primaryDocument": [row[4] for row in rows],
    }


@pytest.fixture
def mock_sec(monkeypatch):
    recent = _filing_records(
        (
            "0001045810-24-000001",
            "10-K",
            "2024-01-28",
            "2024-02-21",
            "nvda-20240128.htm",
        ),
        (
            "0001045810-26-000001",
            "10-K",
            "2026-01-25",
            "2026-02-25",
            "nvda-20260125.htm",
        ),
        (
            "0001045810-26-000002",
            "10-Q",
            "2026-04-26",
            "2026-05-27",
            "nvda-20260426.htm",
        ),
        (
            "0001045810-26-000003",
            "10-K/A",
            "2026-01-25",
            "2026-03-01",
            "amendment.htm",
        ),
    )

    historical = _filing_records(
        (
            "0001045810-20-000001",
            "10-K",
            "2020-01-26",
            "2020-02-20",
            "nvda-20200126.htm",
        ),
    )

    submissions = Mock(
        return_value={
            "filings": {
                "recent": recent,
                "files": [
                    {
                        "name": "CIK0001045810-submissions-001.json",
                        "filingTo": "2021-12-31",
                    }
                ],
            }
        }
    )

    history = Mock(return_value=historical)

    monkeypatch.setattr(
        document_loader,
        "resolve_cik_from_ticker",
        Mock(return_value="0001045810"),
    )

    monkeypatch.setattr(
        document_loader,
        "get_company_submissions",
        submissions,
    )

    monkeypatch.setattr(
        document_loader,
        "get_submission_history",
        history,
    )

    return history


def test_list_annual_filings(mock_sec):
    filings = document_loader.list_filings(
        ticker=" nvda ",
        form="10-K",
        limit=2,
    )

    assert len(filings) == 2

    assert [filing.report_date for filing in filings] == [
        "2026-01-25",
        "2024-01-28",
    ]

    assert all(filing.ticker == "NVDA" for filing in filings)
    assert all(filing.form == "10-K" for filing in filings)

    mock_sec.assert_not_called()


def test_list_quarterly_filings(mock_sec):
    filings = document_loader.list_filings(
        ticker="NVDA",
        form="10-Q",
    )

    assert len(filings) == 1
    assert filings[0].form == "10-Q"
    assert filings[0].report_date == "2026-04-26"

    mock_sec.assert_not_called()


def test_exact_historical_report_date(mock_sec):
    filings = document_loader.list_filings(
        ticker="NVDA",
        form="10-K",
        report_date="2020-01-26",
    )

    assert len(filings) == 1
    assert filings[0].report_date == "2020-01-26"

    mock_sec.assert_called_once_with(
        "0001045810",
        "CIK0001045810-submissions-001.json",
    )


def test_amended_filing(mock_sec):
    filings = document_loader.list_filings(
        ticker="NVDA",
        form="10-K/A",
    )

    assert len(filings) == 1
    assert filings[0].form == "10-K/A"
    assert filings[0].primary_document == "amendment.htm"


def test_missing_filing(mock_sec):
    filings = document_loader.list_filings(
        ticker="NVDA",
        report_date="2099-12-31",
    )

    assert filings == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"form": "8-K"},
        {"limit": 0},
        {"report_date": "2026-99-99"},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        document_loader.list_filings(
            ticker="NVDA",
            **kwargs,
        )


def test_load_filing(monkeypatch):
    metadata = document_loader.FilingMetadata(
        ticker="NVDA",
        cik="0001045810",
        accession_number="0001045810-26-000001",
        form="10-K",
        report_date="2026-01-25",
        filing_date="2026-02-25",
        primary_document="nvda-20260125.htm",
    )

    source = "https://www.sec.gov/example.htm"
    content = b"<html>Financial report</html>"

    mock_download = Mock(return_value=(source, content))

    monkeypatch.setattr(
        document_loader,
        "download_filing",
        mock_download,
    )

    document = document_loader.load_filing(metadata)

    assert document.metadata == metadata
    assert document.source == source
    assert document.content == content

    mock_download.assert_called_once_with(
        cik=metadata.cik,
        accession_number=metadata.accession_number,
        primary_document=metadata.primary_document,
    )