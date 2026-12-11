"""Load financial filings and metadata from SEC EDGAR."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from adam.clients.sec_edgar_client import (
    download_filing,
    get_company_submissions,
    get_submission_history,
    resolve_cik_from_ticker,
)


FilingForm = Literal["10-K", "10-Q", "10-K/A", "10-Q/A"]

_SUPPORTED_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


@dataclass(frozen=True)
class FilingMetadata:
    """Metadata identifying a financial filing."""

    ticker: str
    cik: str
    accession_number: str
    form: str
    report_date: str
    filing_date: str
    primary_document: str


@dataclass(frozen=True)
class FilingDocument:
    """Financial filing with source metadata and original HTML."""

    metadata: FilingMetadata
    source: str
    content: bytes


def _extract_filings(
    records: dict,
    ticker: str,
    cik: str,
    form: FilingForm,
    report_date: str | None,
) -> list[FilingMetadata]:
    """Extract matching filings from SEC column-oriented records."""
    filings = []

    for (
        accession_number,
        filing_form,
        period_end,
        filing_date,
        primary_document,
    ) in zip(
        records["accessionNumber"],
        records["form"],
        records["reportDate"],
        records["filingDate"],
        records["primaryDocument"],
        strict=True,
    ):
        if filing_form != form:
            continue

        if not period_end:
            continue

        if report_date is not None and period_end != report_date:
            continue

        filings.append(
            FilingMetadata(
                ticker=ticker,
                cik=cik,
                accession_number=accession_number,
                form=filing_form,
                report_date=period_end,
                filing_date=filing_date,
                primary_document=primary_document,
            )
        )

    return filings


def list_filings(
    ticker: str,
    form: FilingForm = "10-K",
    report_date: str | None = None,
    limit: int = 1,
) -> list[FilingMetadata]:
    """Retrieve financial filing metadata for a company.

    Searches recent SEC submissions and additional historical
    submission files when the recent records are insufficient.
    Original filings and amendments are treated as distinct forms.

    Args:
        ticker: Company stock ticker.
        form: SEC financial filing type.
        report_date: Optional exact reporting period end date
            in YYYY-MM-DD format.
        limit: Maximum number of filings to return.

    Returns:
        Matching filing metadata ordered by reporting period
        and filing date, most recent first.

    Raises:
        ValueError: If the input arguments are invalid.
    """
    if form not in _SUPPORTED_FORMS:
        raise ValueError(f"Unsupported filing form: {form}")

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if report_date is not None:
        if date.fromisoformat(report_date).isoformat() != report_date:
            raise ValueError(
                "Report date must use YYYY-MM-DD format."
            )

    ticker = ticker.strip().upper()
    cik = resolve_cik_from_ticker(ticker)

    submissions = get_company_submissions(cik)
    filing_history = submissions["filings"]

    filings = _extract_filings(
        records=filing_history["recent"],
        ticker=ticker,
        cik=cik,
        form=form,
        report_date=report_date,
    )

    unique_filings = {
        filing.accession_number: filing
        for filing in filings
    }

    if len(unique_filings) < limit:
        historical_files = sorted(
            filing_history.get("files", []),
            key=lambda item: item["filingTo"],
            reverse=True,
        )

        for historical_file in historical_files:
            records = get_submission_history(
                cik,
                historical_file["name"],
            )

            historical_filings = _extract_filings(
                records=records,
                ticker=ticker,
                cik=cik,
                form=form,
                report_date=report_date,
            )

            for filing in historical_filings:
                unique_filings.setdefault(
                    filing.accession_number,
                    filing,
                )

            if len(unique_filings) >= limit:
                break

    ordered_filings = sorted(
        unique_filings.values(),
        key=lambda filing: (
            filing.report_date,
            filing.filing_date,
        ),
        reverse=True,
    )

    return ordered_filings[:limit]


def load_filing(metadata: FilingMetadata) -> FilingDocument:
    """Download the primary HTML document of a financial filing.

    Args:
        metadata: Metadata identifying the SEC filing.

    Returns:
        Filing document containing metadata, source URL,
        and original HTML content.
    """
    source, content = download_filing(
        cik=metadata.cik,
        accession_number=metadata.accession_number,
        primary_document=metadata.primary_document,
    )

    return FilingDocument(
        metadata=metadata,
        source=source,
        content=content,
    )