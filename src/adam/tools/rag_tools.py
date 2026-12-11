"""Tools for retrieving information from SEC financial filings."""

from dataclasses import asdict

from langchain_core.tools import tool

from adam.rag.document_loader import FilingForm, list_filings
from adam.rag.embeddings import create_embeddings
from adam.rag.indexer import ensure_filing_index
from adam.rag.retriever import retrieve_filing_context
from adam.rag.vector_store import open_vector_store


@tool
def search_company_filings(
    ticker: str,
    query: str,
    form: FilingForm = "10-K",
    report_date: str | None = None,
    limit: int = 1,
) -> dict:
    """Search financial filings for relevant textual information.

    Uses hierarchical retrieval to find relevant passages in
    SEC financial filings and return their broader context,
    reporting metadata, and source URLs.

    Args:
        ticker: Company stock ticker symbol.
        query: Natural language question or search query.
        form: SEC filing type: 10-K, 10-Q, 10-K/A, or 10-Q/A.
        report_date: Optional exact reporting period end date
            in YYYY-MM-DD format.
        limit: Maximum number of filings to search, from 1 to 5.
            Defaults to the latest matching filing.

    Returns:
        Selected filing metadata, relevant parent chunks,
        similarity scores, source URLs, and retrieval limitations.
    """
    ticker = ticker.strip().upper()
    query = query.strip()

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= limit <= 5:
        raise ValueError("Filing limit must be between 1 and 5.")

    filings = list_filings(
        ticker=ticker,
        form=form,
        report_date=report_date,
        limit=limit,
    )

    response = {
        "ticker": ticker,
        "query": query,
        "form": form,
        "requested_report_date": report_date,
        "requested_filing_count": limit,
        "filing_count": len(filings),
        "filings": [asdict(filing) for filing in filings],
        "results": [],
        "result_count": 0,
        "warnings": [],
    }

    if not filings:
        response["warnings"].append(
            "No filings matching the requested criteria were found."
        )
        return response

    if len(filings) < limit:
        response["warnings"].append(
            "Fewer filings were found than requested."
        )

    embeddings = create_embeddings()

    with open_vector_store() as client:
        for filing in filings:
            ensure_filing_index(
                client=client,
                metadata=filing,
                embeddings=embeddings,
            )

        results = retrieve_filing_context(
            client=client,
            query=query,
            filings=filings,
            embeddings=embeddings,
        )

    response["results"] = results
    response["result_count"] = len(results)

    if not results:
        response["warnings"].append(
            "No matching document passages were retrieved."
        )

    return response