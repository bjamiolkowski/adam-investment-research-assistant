"""Unit tests for financial filing retrieval tools."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from adam.rag.document_loader import FilingMetadata
from adam.tools import rag_tools


@pytest.fixture
def metadata():
    return FilingMetadata(
        ticker="NVDA",
        cik="0001045810",
        accession_number="0001045810-26-000001",
        form="10-K",
        report_date="2026-01-25",
        filing_date="2026-02-25",
        primary_document="report.htm",
    )


@pytest.fixture
def dependencies(monkeypatch, metadata):
    dependencies = SimpleNamespace(
        client=Mock(),
        embeddings=Mock(),
        list_filings=Mock(return_value=[metadata]),
        create_embeddings=Mock(),
        ensure_index=Mock(),
        retrieve=Mock(return_value=[]),
        open_store=Mock(),
    )

    dependencies.create_embeddings.return_value = (
        dependencies.embeddings
    )

    dependencies.open_store.return_value = nullcontext(
        dependencies.client
    )

    monkeypatch.setattr(
        rag_tools,
        "list_filings",
        dependencies.list_filings,
    )

    monkeypatch.setattr(
        rag_tools,
        "create_embeddings",
        dependencies.create_embeddings,
    )

    monkeypatch.setattr(
        rag_tools,
        "ensure_filing_index",
        dependencies.ensure_index,
    )

    monkeypatch.setattr(
        rag_tools,
        "retrieve_filing_context",
        dependencies.retrieve,
    )

    monkeypatch.setattr(
        rag_tools,
        "open_vector_store",
        dependencies.open_store,
    )

    return dependencies


def test_search_company_filings(metadata, dependencies):
    older_filing = replace(
        metadata,
        accession_number="0001045810-25-000001",
        report_date="2025-01-26",
    )

    filings = [metadata, older_filing]

    dependencies.list_filings.return_value = filings

    dependencies.retrieve.return_value = [
        {
            "parent_id": "parent-1",
            "text": "Supply chain risks.",
            "score": 0.85,
            "source": "https://www.sec.gov/example.htm",
        }
    ]

    result = rag_tools.search_company_filings.invoke({
        "ticker": " nvda ",
        "query": " Supply chain risks ",
        "form": "10-K",
        "limit": 2,
    })

    assert result["ticker"] == "NVDA"
    assert result["query"] == "Supply chain risks"
    assert result["filing_count"] == 2
    assert result["result_count"] == 1
    assert result["results"] == dependencies.retrieve.return_value
    assert result["warnings"] == []

    dependencies.list_filings.assert_called_once_with(
        ticker="NVDA",
        form="10-K",
        report_date=None,
        limit=2,
    )

    dependencies.create_embeddings.assert_called_once_with()
    dependencies.open_store.assert_called_once_with()

    assert dependencies.ensure_index.call_args_list == [
        call(
            client=dependencies.client,
            metadata=filing,
            embeddings=dependencies.embeddings,
        )
        for filing in filings
    ]

    dependencies.retrieve.assert_called_once_with(
        client=dependencies.client,
        query="Supply chain risks",
        filings=filings,
        embeddings=dependencies.embeddings,
    )


def test_no_filings(dependencies):
    dependencies.list_filings.return_value = []

    result = rag_tools.search_company_filings.invoke({
        "ticker": "NVDA",
        "query": "Business risks",
        "report_date": "2099-12-31",
    })

    assert result["filing_count"] == 0
    assert result["result_count"] == 0
    assert result["results"] == []
    assert result["warnings"]

    dependencies.list_filings.assert_called_once_with(
        ticker="NVDA",
        form="10-K",
        report_date="2099-12-31",
        limit=1,
    )

    dependencies.create_embeddings.assert_not_called()
    dependencies.open_store.assert_not_called()
    dependencies.ensure_index.assert_not_called()
    dependencies.retrieve.assert_not_called()


def test_retrieval_warnings(dependencies):
    result = rag_tools.search_company_filings.invoke({
        "ticker": "NVDA",
        "query": "Business risks",
        "limit": 3,
    })

    assert result["filing_count"] == 1
    assert result["result_count"] == 0

    assert (
        "Fewer filings were found than requested."
        in result["warnings"]
    )

    assert (
        "No matching document passages were retrieved."
        in result["warnings"]
    )


@pytest.mark.parametrize(
    "invalid_arguments",
    [
        {"ticker": " "},
        {"query": " "},
        {"limit": 0},
        {"limit": 6},
    ],
)
def test_invalid_arguments(dependencies, invalid_arguments):
    arguments = {
        "ticker": "NVDA",
        "query": "Business risks",
        **invalid_arguments,
    }

    with pytest.raises(ValueError):
        rag_tools.search_company_filings.invoke(arguments)

    dependencies.list_filings.assert_not_called()
    dependencies.create_embeddings.assert_not_called()
    dependencies.open_store.assert_not_called()


def test_indexing_failure(dependencies):
    dependencies.ensure_index.side_effect = RuntimeError(
        "Indexing failed."
    )

    with pytest.raises(RuntimeError, match="Indexing failed"):
        rag_tools.search_company_filings.invoke({
            "ticker": "NVDA",
            "query": "Business risks",
        })

    dependencies.retrieve.assert_not_called()