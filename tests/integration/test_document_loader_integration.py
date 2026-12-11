"""Integration tests for SEC financial filing retrieval."""

import os

import pytest

from adam.rag.document_loader import list_filings, load_filing
from adam.rag.document_parser import parse_filing
from adam.rag.chunker import chunk_filing


pytestmark = pytest.mark.skipif(
    os.getenv("ADAM_RUN_SEC_TESTS") != "1",
    reason="Live SEC EDGAR integration tests are disabled.",
)


@pytest.mark.parametrize("form", ["10-K", "10-Q"])
def test_load_latest_filing(form):
    filings = list_filings(
        ticker="NVDA",
        form=form,
        limit=1,
    )

    assert len(filings) == 1
    assert filings[0].form == form
    assert filings[0].report_date

    document = load_filing(filings[0])

    assert document.metadata == filings[0]
    assert document.source.startswith(
        "https://www.sec.gov/Archives/edgar/data/"
    )
    assert isinstance(document.content, bytes)
    assert document.content
    assert b"<html" in document.content.lower()

    sections = parse_filing(document)

    assert sections
    assert all(section.text.strip() for section in sections)

    parents, children = chunk_filing(sections)

    assert parents
    assert children

    parent_ids = {parent.parent_id for parent in parents}

    assert all(
        child.parent_id in parent_ids
        for child in children
    )

    assert all(
        parent.metadata == document.metadata
        and parent.source == document.source
        for parent in parents
    )