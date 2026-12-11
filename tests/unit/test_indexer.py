"""Unit tests for financial filing indexing."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adam.rag import indexer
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
def pipeline(monkeypatch):
    dependencies = SimpleNamespace(
        is_indexed=Mock(return_value=False),
        load=Mock(),
        parse=Mock(),
        chunk=Mock(),
        store=Mock(),
        embeddings=Mock(),
        client=Mock(),
    )

    dependencies.parents = [Mock()]

    dependencies.children = [
        SimpleNamespace(text="Supply chain risks."),
        SimpleNamespace(text="Cybersecurity risks."),
    ]

    dependencies.vectors = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    dependencies.chunk.return_value = (
        dependencies.parents,
        dependencies.children,
    )

    dependencies.embeddings.embed_documents.return_value = (
        dependencies.vectors
    )

    monkeypatch.setattr(
        indexer, "is_filing_indexed", dependencies.is_indexed
    )
    monkeypatch.setattr(
        indexer, "load_filing", dependencies.load
    )
    monkeypatch.setattr(
        indexer, "parse_filing", dependencies.parse
    )
    monkeypatch.setattr(
        indexer, "chunk_filing", dependencies.chunk
    )
    monkeypatch.setattr(
        indexer, "store_filing", dependencies.store
    )

    return dependencies


def test_reuse_existing_index(metadata, pipeline):
    pipeline.is_indexed.return_value = True

    result = indexer.ensure_filing_index(
        pipeline.client,
        metadata,
        pipeline.embeddings,
    )

    assert result is False

    pipeline.is_indexed.assert_called_once_with(
        pipeline.client,
        metadata,
    )

    pipeline.load.assert_not_called()
    pipeline.parse.assert_not_called()
    pipeline.chunk.assert_not_called()
    pipeline.embeddings.embed_documents.assert_not_called()
    pipeline.store.assert_not_called()


def test_create_filing_index(metadata, pipeline):
    result = indexer.ensure_filing_index(
        pipeline.client,
        metadata,
        pipeline.embeddings,
    )

    assert result is True

    pipeline.load.assert_called_once_with(metadata)

    pipeline.parse.assert_called_once_with(
        pipeline.load.return_value
    )

    pipeline.chunk.assert_called_once_with(
        pipeline.parse.return_value
    )

    pipeline.embeddings.embed_documents.assert_called_once_with(
        [
            "Supply chain risks.",
            "Cybersecurity risks.",
        ]
    )

    pipeline.store.assert_called_once_with(
        client=pipeline.client,
        parents=pipeline.parents,
        children=pipeline.children,
        vectors=pipeline.vectors,
    )


@pytest.mark.parametrize(
    "empty_component",
    ["parents", "children"],
)
def test_empty_filing(metadata, pipeline, empty_component):
    if empty_component == "parents":
        pipeline.chunk.return_value = (
            [],
            pipeline.children,
        )
    else:
        pipeline.chunk.return_value = (
            pipeline.parents,
            [],
        )

    with pytest.raises(ValueError, match="no indexable text"):
        indexer.ensure_filing_index(
            pipeline.client,
            metadata,
            pipeline.embeddings,
        )

    pipeline.embeddings.embed_documents.assert_not_called()
    pipeline.store.assert_not_called()


def test_embedding_failure(metadata, pipeline):
    pipeline.embeddings.embed_documents.side_effect = (
        RuntimeError("Embedding provider unavailable.")
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding provider unavailable",
    ):
        indexer.ensure_filing_index(
            pipeline.client,
            metadata,
            pipeline.embeddings,
        )

    pipeline.store.assert_not_called()