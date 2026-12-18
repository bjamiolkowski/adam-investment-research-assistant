"""Persistent vector storage for hierarchical financial document retrieval."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from threading import Lock

from qdrant_client import QdrantClient, models

from adam.config import (
    DEFAULT_EMBEDDING_MODEL,
    FILING_INDEX_DIR,
    RAG_CHILD_CHUNK_OVERLAP,
    RAG_CHILD_CHUNK_SIZE,
    RAG_EMBEDDING_DIMENSION,
    RAG_INDEX_VERSION,
    RAG_PARENT_CHUNK_OVERLAP,
    RAG_PARENT_CHUNK_SIZE,
)
from adam.rag.chunker import ChildChunk, ParentChunk
from adam.rag.document_loader import FilingMetadata


_STORE_LOCK = Lock()


def _collection_name() -> str:
    """Generate a collection name for the current indexing configuration."""
    configuration = (
        RAG_INDEX_VERSION,
        DEFAULT_EMBEDDING_MODEL,
        RAG_EMBEDDING_DIMENSION,
        RAG_PARENT_CHUNK_SIZE,
        RAG_PARENT_CHUNK_OVERLAP,
        RAG_CHILD_CHUNK_SIZE,
        RAG_CHILD_CHUNK_OVERLAP,
    )

    fingerprint = sha256(
        repr(configuration).encode("utf-8")
    ).hexdigest()[:16]

    return f"sec_filings_{fingerprint}"


@contextmanager
def open_vector_store() -> Iterator[QdrantClient]:
    """Open the persistent local vector store.

    Serializes local database access within the application
    process and releases database resources when finished.

    Yields:
        Qdrant client with the required collection initialized.
    """
    with _STORE_LOCK:
        client = QdrantClient(
            path=str(FILING_INDEX_DIR / "qdrant"),
        )

        try:
            collection = _collection_name()

            if not client.collection_exists(collection):
                client.create_collection(
                    collection_name=collection,
                    vectors_config=models.VectorParams(
                        size=RAG_EMBEDDING_DIMENSION,
                        distance=models.Distance.COSINE,
                    ),
                )

            yield client

        finally:
            client.close()


def _filing_filter(
    cik: str,
    accession_numbers: list[str],
) -> models.Filter:
    """Restrict vector operations to selected company filings."""
    return models.Filter(
        must=[
            models.FieldCondition(
                key="cik",
                match=models.MatchValue(value=cik),
            ),
            models.FieldCondition(
                key="accession_number",
                match=models.MatchAny(any=accession_numbers),
            ),
        ]
    )


def is_filing_indexed(
    client: QdrantClient,
    metadata: FilingMetadata,
) -> bool:
    """Check whether a complete index exists for a financial filing."""
    filing_filter = _filing_filter(
        metadata.cik,
        [metadata.accession_number],
    )

    records, _ = client.scroll(
        collection_name=_collection_name(),
        scroll_filter=filing_filter,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )

    if not records or not records[0].payload:
        return False

    expected_count = records[0].payload.get(
        "expected_child_count"
    )

    if not isinstance(expected_count, int) or expected_count < 1:
        return False

    actual_count = client.count(
        collection_name=_collection_name(),
        count_filter=filing_filter,
        exact=True,
    ).count

    return actual_count == expected_count


def store_filing(
    client: QdrantClient,
    parents: list[ParentChunk],
    children: list[ChildChunk],
    vectors: list[list[float]],
) -> None:
    """Store child vectors and their associated parent context.

    Replaces any existing index for the same filing after
    validating the supplied chunks and embedding dimensions.

    Args:
        client: Initialized Qdrant client.
        parents: Parent chunks from a single financial filing.
        children: Searchable child chunks.
        vectors: Embeddings corresponding to the child chunks.

    Raises:
        ValueError: If chunks or vectors are inconsistent.
    """
    if not parents or not children:
        raise ValueError("Cannot store an empty filing index.")

    if len(children) != len(vectors):
        raise ValueError("Child chunk and vector counts do not match.")

    if any(
        len(vector) != RAG_EMBEDDING_DIMENSION
        for vector in vectors
    ):
        raise ValueError("Invalid embedding dimensions.")

    metadata = parents[0].metadata

    if any(parent.metadata != metadata for parent in parents):
        raise ValueError("Chunks must belong to the same filing.")

    parent_map = {
        parent.parent_id: parent
        for parent in parents
    }

    if len(parent_map) != len(parents):
        raise ValueError("Duplicate parent chunk identifiers.")

    if len({child.child_id for child in children}) != len(children):
        raise ValueError("Duplicate child chunk identifiers.")

    if {child.parent_id for child in children} != set(parent_map):
        raise ValueError("Invalid parent-child relationships.")

    points = []

    for child, vector in zip(children, vectors, strict=True):
        parent = parent_map[child.parent_id]

        payload = {
            **asdict(parent.metadata),
            "source": parent.source,
            "part": parent.part,
            "item": parent.item,
            "section": parent.section,
            "parent_id": parent.parent_id,
            "parent_text": parent.text,
            "child_text": child.text,
            "expected_child_count": len(children),
        }

        points.append(
            models.PointStruct(
                id=child.child_id,
                vector=vector,
                payload=payload,
            )
        )

    collection = _collection_name()

    client.delete(
        collection_name=collection,
        points_selector=models.FilterSelector(
            filter=_filing_filter(
                metadata.cik,
                [metadata.accession_number],
            )
        ),
        wait=True,
    )

    client.upsert(
        collection_name=collection,
        points=points,
        wait=True,
    )


def search_filing_chunks(
    client: QdrantClient,
    query_vector: list[float],
    cik: str,
    accession_numbers: list[str],
    limit: int,
) -> list[models.ScoredPoint]:
    """Search child chunks within the selected financial filings.

    Args:
        client: Initialized Qdrant client.
        query_vector: Embedding of the search query.
        cik: SEC company identifier.
        accession_numbers: Identifiers of indexed filings.
        limit: Maximum number of matching child chunks.

    Returns:
        Scored child chunks with parent context and source metadata.
    """
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if len(query_vector) != RAG_EMBEDDING_DIMENSION:
        raise ValueError("Invalid query embedding dimensions.")

    if not accession_numbers:
        return []

    result = client.query_points(
        collection_name=_collection_name(),
        query=query_vector,
        query_filter=_filing_filter(
            cik,
            accession_numbers,
        ),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    return result.points

def iter_filing_parents(
    client: QdrantClient, metadata: FilingMetadata,
) -> Iterator[dict]:
    """Yield unique parent passages from one indexed filing without vectors."""
    offset = None
    seen = set()
    while True:
        records, offset = client.scroll(
            collection_name=_collection_name(),
            scroll_filter=_filing_filter(metadata.cik, [metadata.accession_number]),
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for record in records:
            payload = record.payload or {}
            parent_id = payload.get("parent_id")
            if parent_id and parent_id not in seen:
                seen.add(parent_id)
                yield payload
        if offset is None:
            break
