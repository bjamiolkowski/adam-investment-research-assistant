"""Unit tests for hierarchical financial document retrieval."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adam.rag import retriever
from adam.rag.document_loader import FilingMetadata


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
def dependencies(monkeypatch):
    client = Mock()
    embeddings = Mock()

    embeddings.embed_query.return_value = [1.0, 0.0]

    search = Mock(return_value=[])

    monkeypatch.setattr(
        retriever,
        "search_filing_chunks",
        search,
    )

    return SimpleNamespace(
        client=client,
        embeddings=embeddings,
        search=search,
    )


def _make_match(
    metadata,
    parent_id,
    score,
    child_text="Financial risk information.",
):
    """Create a representative vector search result."""
    return SimpleNamespace(
        score=score,
        payload={
            "parent_id": parent_id,
            "parent_text": f"Parent context {parent_id}",
            "child_text": child_text,
            "ticker": metadata.ticker,
            "cik": metadata.cik,
            "accession_number": metadata.accession_number,
            "form": metadata.form,
            "report_date": metadata.report_date,
            "filing_date": metadata.filing_date,
            "part": "I",
            "item": "1A",
            "section": "Risk Factors",
            "source": "https://www.sec.gov/example.htm",
        },
    )


def test_ranking_and_parent_deduplication(
    metadata,
    dependencies,
):
    dependencies.search.return_value = [
        _make_match(metadata, "parent-1", 0.60),
        _make_match(metadata, "parent-2", 0.80),
        _make_match(
            metadata,
            "parent-1",
            0.90,
            child_text="Most relevant child.",
        ),
        _make_match(metadata, "parent-3", 0.70),
    ]

    results = retriever.retrieve_filing_context(
        client=dependencies.client,
        query="Supply chain risks",
        filings=[metadata],
        embeddings=dependencies.embeddings,
        top_k=2,
    )

    assert len(results) == 2

    assert [result["parent_id"] for result in results] == [
        "parent-1",
        "parent-2",
    ]

    assert [result["score"] for result in results] == [
        0.90,
        0.80,
    ]

    assert results[0]["matched_child_text"] == (
        "Most relevant child."
    )

    assert results[0]["text"] == "Parent context parent-1"
    assert results[0]["section"] == "Risk Factors"
    assert results[0]["report_date"] == metadata.report_date
    assert results[0]["accession_number"] == metadata.accession_number
    assert results[0]["source"] == "https://www.sec.gov/example.htm"


def test_search_across_multiple_filings(
    metadata,
    dependencies,
):
    older_filing = replace(
        metadata,
        accession_number="0001045810-25-000001",
        report_date="2025-01-26",
    )

    dependencies.search.return_value = [
        _make_match(metadata, "parent-1", 0.70),
        _make_match(older_filing, "parent-2", 0.90),
    ]

    results = retriever.retrieve_filing_context(
        client=dependencies.client,
        query="  Business risks  ",
        filings=[metadata, older_filing, metadata],
        embeddings=dependencies.embeddings,
        top_k=2,
    )

    dependencies.embeddings.embed_query.assert_called_once_with(
        "Business risks"
    )

    dependencies.search.assert_called_once_with(
        client=dependencies.client,
        query_vector=[1.0, 0.0],
        cik=metadata.cik,
        accession_numbers=sorted([
            metadata.accession_number,
            older_filing.accession_number,
        ]),
        limit=max(retriever.RAG_CHILD_TOP_K, 2),
    )

    assert results[0]["report_date"] == "2025-01-26"
    assert results[1]["report_date"] == "2026-01-25"


def test_no_search_results(metadata, dependencies):
    results = retriever.retrieve_filing_context(
        dependencies.client,
        "Business risks",
        [metadata],
        dependencies.embeddings,
    )

    assert results == []
    dependencies.search.assert_called_once()


def test_no_filings(dependencies):
    results = retriever.retrieve_filing_context(
        dependencies.client,
        "Business risks",
        [],
        dependencies.embeddings,
    )

    assert results == []

    dependencies.embeddings.embed_query.assert_not_called()
    dependencies.search.assert_not_called()


@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        ("", 5),
        ("   ", 5),
        ("Business risks", 0),
        ("Business risks", -1),
    ],
)
def test_invalid_arguments(
    metadata,
    dependencies,
    query,
    top_k,
):
    with pytest.raises(ValueError):
        retriever.retrieve_filing_context(
            dependencies.client,
            query,
            [metadata],
            dependencies.embeddings,
            top_k=top_k,
        )

    dependencies.embeddings.embed_query.assert_not_called()
    dependencies.search.assert_not_called()


def test_filings_from_different_companies(
    metadata,
    dependencies,
):
    other_company = replace(
        metadata,
        ticker="AAPL",
        cik="0000320193",
    )

    with pytest.raises(ValueError, match="same company"):
        retriever.retrieve_filing_context(
            dependencies.client,
            "Business risks",
            [metadata, other_company],
            dependencies.embeddings,
        )

    dependencies.embeddings.embed_query.assert_not_called()
    dependencies.search.assert_not_called()


def test_missing_payload(metadata, dependencies):
    dependencies.search.return_value = [
        SimpleNamespace(score=0.90, payload=None)
    ]

    with pytest.raises(RuntimeError, match="no payload"):
        retriever.retrieve_filing_context(
            dependencies.client,
            "Business risks",
            [metadata],
            dependencies.embeddings,
        )

def test_segment_tables_supplement_semantic_results(metadata, dependencies, monkeypatch):
    segment = _make_match(metadata, "segment-table", 0.1).payload
    segment["parent_text"] = """Net sales by reportable segment
(in millions)
2026 | 2025
Compute | $ | 60 | 50
Graphics | $ | 40 | 30
Total net sales | $ | 100 | 80
"""
    dependencies.search.return_value = [_make_match(metadata, "semantic", 0.9)]
    monkeypatch.setattr(retriever, "iter_filing_parents", Mock(return_value=[segment]))
    results = retriever.retrieve_filing_context(
        dependencies.client, "Revenue by reportable segment", [metadata],
        dependencies.embeddings, top_k=1,
    )
    assert [row["parent_id"] for row in results] == ["semantic", "segment-table"]
    assert results[-1]["retrieval_method"] == "segment_table"
    assert results[-1]["score"] is None
