"""Tests for persistent hierarchical vector storage."""

from dataclasses import replace

import pytest
from qdrant_client import models

from adam.config import RAG_EMBEDDING_DIMENSION
from adam.rag import vector_store
from adam.rag.chunker import chunk_filing
from adam.rag.document_loader import FilingMetadata
from adam.rag.document_parser import FilingSection


@pytest.fixture
def filing_chunks(monkeypatch, tmp_path):
    """Create representative filing chunks and isolated vector storage."""
    monkeypatch.setattr(
        vector_store,
        "FILING_INDEX_DIR",
        tmp_path,
    )

    metadata = FilingMetadata(
        ticker="NVDA",
        cik="0001045810",
        accession_number="0001045810-26-000001",
        form="10-K",
        report_date="2026-01-25",
        filing_date="2026-02-25",
        primary_document="report.htm",
    )

    sections = [
        FilingSection(
            metadata=metadata,
            source="https://www.sec.gov/example.htm",
            part="I",
            item="1A",
            section="Risk Factors",
            text="Supply chain disruptions may affect production.",
        ),
        FilingSection(
            metadata=metadata,
            source="https://www.sec.gov/example.htm",
            part="I",
            item="1C",
            section="Cybersecurity",
            text="The company is exposed to cybersecurity threats.",
        ),
    ]

    parents, children = chunk_filing(sections)

    vector = [1.0] + [0.0] * (RAG_EMBEDDING_DIMENSION - 1)
    vectors = [vector for _ in children]

    return metadata, parents, children, vectors


def test_storage_and_persistence(filing_chunks):
    metadata, parents, children, vectors = filing_chunks

    with vector_store.open_vector_store() as client:
        assert not vector_store.is_filing_indexed(
            client, metadata
        )

        vector_store.store_filing(
            client, parents, children, vectors
        )

        assert vector_store.is_filing_indexed(
            client, metadata
        )

    with vector_store.open_vector_store() as client:
        assert vector_store.is_filing_indexed(
            client, metadata
        )


def test_vector_search_and_parent_context(filing_chunks):
    metadata, parents, children, vectors = filing_chunks

    with vector_store.open_vector_store() as client:
        vector_store.store_filing(
            client, parents, children, vectors
        )

        results = vector_store.search_filing_chunks(
            client=client,
            query_vector=vectors[0],
            cik=metadata.cik,
            accession_numbers=[metadata.accession_number],
            limit=5,
        )

        assert len(results) == len(children)

        parent_map = {
            parent.parent_id: parent
            for parent in parents
        }

        for result in results:
            payload = result.payload
            parent = parent_map[payload["parent_id"]]

            assert payload["parent_text"] == parent.text
            assert payload["section"] == parent.section
            assert payload["source"] == parent.source
            assert result.score == pytest.approx(1.0)


def test_metadata_filtering(filing_chunks):
    metadata, parents, children, vectors = filing_chunks

    with vector_store.open_vector_store() as client:
        vector_store.store_filing(
            client, parents, children, vectors
        )

        for cik, accessions in [
            ("0000000001", [metadata.accession_number]),
            (metadata.cik, ["0001045810-25-000001"]),
            (metadata.cik, []),
        ]:
            results = vector_store.search_filing_chunks(
                client=client,
                query_vector=vectors[0],
                cik=cik,
                accession_numbers=accessions,
                limit=5,
            )

            assert results == []


def test_reindexing_does_not_create_duplicates(filing_chunks):
    metadata, parents, children, vectors = filing_chunks

    with vector_store.open_vector_store() as client:
        for _ in range(2):
            vector_store.store_filing(
                client, parents, children, vectors
            )

        results = vector_store.search_filing_chunks(
            client=client,
            query_vector=vectors[0],
            cik=metadata.cik,
            accession_numbers=[metadata.accession_number],
            limit=10,
        )

        assert len(results) == len(children)
        assert vector_store.is_filing_indexed(
            client, metadata
        )


def test_incomplete_index_detection(filing_chunks):
    metadata, parents, children, vectors = filing_chunks

    with vector_store.open_vector_store() as client:
        vector_store.store_filing(
            client, parents, children, vectors
        )

        client.delete(
            collection_name=vector_store._collection_name(),
            points_selector=models.PointIdsList(
                points=[children[0].child_id]
            ),
            wait=True,
        )

        assert not vector_store.is_filing_indexed(
            client, metadata
        )


@pytest.mark.parametrize(
    "invalid_input",
    ["vector_count", "vector_dimension", "parent_id"],
)
def test_invalid_filing_index(filing_chunks, invalid_input):
    metadata, parents, children, vectors = filing_chunks

    if invalid_input == "vector_count":
        vectors = vectors[:-1]

    elif invalid_input == "vector_dimension":
        vectors = [[1.0] for _ in children]

    elif invalid_input == "parent_id":
        children = [
            replace(child, parent_id="unknown-parent")
            for child in children
        ]

    with vector_store.open_vector_store() as client:
        with pytest.raises(ValueError):
            vector_store.store_filing(
                client, parents, children, vectors
            )

        assert not vector_store.is_filing_indexed(
            client, metadata
        )