"""Unit tests for hierarchical financial document chunking."""

from adam.config import (
    RAG_CHILD_CHUNK_SIZE,
    RAG_PARENT_CHUNK_SIZE,
)
from adam.rag.chunker import chunk_filing
from adam.rag.document_loader import FilingMetadata
from adam.rag.document_parser import FilingSection


def _make_section(
    text: str,
    item: str = "1A",
    section: str = "Risk Factors",
) -> FilingSection:
    """Create a representative financial filing section."""
    return FilingSection(
        metadata=FilingMetadata(
            ticker="NVDA",
            cik="0001045810",
            accession_number="0001045810-26-000001",
            form="10-K",
            report_date="2026-01-25",
            filing_date="2026-02-25",
            primary_document="report.htm",
        ),
        source="https://www.sec.gov/example.htm",
        part="I",
        item=item,
        section=section,
        text=text,
    )


def test_hierarchical_chunking():
    section = _make_section(
        "Supply chain disruptions may affect operations. " * 300
    )

    parents, children = chunk_filing([section])

    assert len(parents) > 1
    assert len(children) > len(parents)

    assert all(
        0 < len(parent.text) <= RAG_PARENT_CHUNK_SIZE
        for parent in parents
    )

    assert all(
        0 < len(child.text) <= RAG_CHILD_CHUNK_SIZE
        for child in children
    )

    parent_map = {
        parent.parent_id: parent
        for parent in parents
    }

    assert len(parent_map) == len(parents)
    assert len({c.child_id for c in children}) == len(children)

    for child in children:
        assert child.parent_id in parent_map
        assert child.text in parent_map[child.parent_id].text

    assert {
        child.parent_id for child in children
    } == set(parent_map)


def test_metadata_preservation():
    section = _make_section("Financial risk information.")

    parents, children = chunk_filing([section])

    assert len(parents) == 1
    assert len(children) == 1

    parent = parents[0]

    assert parent.metadata == section.metadata
    assert parent.source == section.source
    assert parent.part == section.part
    assert parent.item == section.item
    assert parent.section == section.section


def test_deterministic_chunk_ids():
    section = _make_section(
        "Financial risk information. " * 300
    )

    first = chunk_filing([section])
    second = chunk_filing([section])

    assert first == second


def test_section_boundaries():
    business = _make_section(
        "Business operations.",
        item="1",
        section="Business",
    )

    risks = _make_section(
        "Supply chain risks.",
        item="1A",
        section="Risk Factors",
    )

    parents, children = chunk_filing([business, risks])

    assert len(parents) == 2
    assert len(children) == 2

    assert parents[0].section == "Business"
    assert parents[0].text == business.text

    assert parents[1].section == "Risk Factors"
    assert parents[1].text == risks.text

    assert parents[0].parent_id != parents[1].parent_id


def test_empty_sections():
    assert chunk_filing([]) == ([], [])
    assert chunk_filing([_make_section("   ")]) == ([], [])