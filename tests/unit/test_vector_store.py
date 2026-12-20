"""Tests for persistent hierarchical vector storage."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from qdrant_client import models

from adam.config import RAG_EMBEDDING_DIMENSION
from adam.rag import vector_store
from adam.rag.chunker import chunk_filing
from adam.rag.document_loader import FilingMetadata
from adam.rag.document_parser import FilingSection


@pytest.fixture(autouse=True)
def local_storage(monkeypatch):
    """Never use a real cloud cluster or credentials in unit tests."""
    monkeypatch.setattr(vector_store, "QDRANT_URL", "")
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "")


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


def test_local_client_without_cloud_configuration(monkeypatch, tmp_path):
    factory = Mock()
    monkeypatch.setattr(vector_store, "QdrantClient", factory)
    monkeypatch.setattr(vector_store, "FILING_INDEX_DIR", tmp_path)
    assert vector_store._create_client() is factory.return_value
    factory.assert_called_once_with(path=str(tmp_path / "qdrant"))


@pytest.mark.parametrize("url,key", [
    ("https://cluster.example:6333", ""),
    ("", "test-key"),
    ("http://cluster.example:6333", "test-key"),
    ("https://user:password@cluster.example:6333", "test-key"),
    ("https://cluster.example/collections/example", "test-key"),
    ("https://cluster.example:99999", "test-key"),
])
def test_invalid_cloud_configuration_does_not_fall_back(monkeypatch, url, key):
    monkeypatch.setattr(vector_store, "QDRANT_URL", url)
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", key)
    factory = Mock()
    monkeypatch.setattr(vector_store, "QdrantClient", factory)
    with pytest.raises(ValueError):
        vector_store._create_client()
    factory.assert_not_called()


def test_cloud_collection_and_filter_indexes_are_initialized(monkeypatch):
    endpoint = "https://cluster.example:6333"
    monkeypatch.setattr(vector_store, "QDRANT_URL", endpoint)
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "fake-cloud-key")
    factory = Mock()
    client = factory.return_value
    client.collection_exists.return_value = False
    client.get_collection.return_value = SimpleNamespace(payload_schema={})
    monkeypatch.setattr(vector_store, "QdrantClient", factory)
    collection = vector_store._collection_name()

    with vector_store.open_vector_store() as store:
        assert store is client
        factory.assert_called_once_with(url=endpoint, api_key="fake-cloud-key", timeout=30)
        client.create_collection.assert_called_once()
        assert client.create_collection.call_args.kwargs["collection_name"] == collection
        assert client.create_payload_index.call_args_list == [
            call(collection_name=collection, field_name=field,
                 field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
            for field in ("cik", "accession_number")
        ]
        client.close.assert_not_called()
    client.close.assert_called_once()


def test_existing_cloud_indexes_are_reused(monkeypatch):
    monkeypatch.setattr(vector_store, "QDRANT_URL", "https://cluster.example")
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "fake-cloud-key")
    factory = Mock()
    client = factory.return_value
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(payload_schema={
        field: SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
        for field in ("cik", "accession_number")
    })
    monkeypatch.setattr(vector_store, "QdrantClient", factory)
    with vector_store.open_vector_store():
        client.create_collection.assert_not_called()
        client.create_payload_index.assert_not_called()
    client.close.assert_called_once()


def test_cloud_indexing_failure_closes_client(monkeypatch):
    monkeypatch.setattr(vector_store, "QDRANT_URL", "https://cluster.example")
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "fake-cloud-key")
    factory = Mock()
    client = factory.return_value
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(payload_schema={})
    client.create_payload_index.side_effect = RuntimeError("unavailable")
    monkeypatch.setattr(vector_store, "QdrantClient", factory)
    with pytest.raises(RuntimeError, match="unavailable"):
        with vector_store.open_vector_store():
            pytest.fail("Failed cloud configuration must not yield a client.")
    client.close.assert_called_once()


def test_cloud_upserts_use_bounded_batches(monkeypatch, filing_chunks):
    metadata, parents, children, vectors = filing_chunks
    monkeypatch.setattr(vector_store, "QDRANT_URL", "https://cluster.example")
    monkeypatch.setattr(vector_store, "_UPSERT_BATCH_SIZE", 1)
    client = Mock()
    vector_store.store_filing(client, parents, children, vectors)
    batches = client.upsert.call_args_list
    assert len(batches) == len(children)
    assert all(len(batch.kwargs["points"]) == 1 for batch in batches)
    assert all(batch.kwargs["wait"] for batch in batches)
    assert [batch.kwargs["points"][0].id for batch in batches] == [
        child.child_id for child in children
    ]
