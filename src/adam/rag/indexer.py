"""Index financial filings for hierarchical document retrieval."""

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from adam.rag.chunker import chunk_filing
from adam.rag.document_loader import FilingMetadata, load_filing
from adam.rag.document_parser import parse_filing
from adam.rag.vector_store import is_filing_indexed, store_filing


def ensure_filing_index(
    client: QdrantClient,
    metadata: FilingMetadata,
    embeddings: Embeddings,
) -> bool:
    """Ensure that a financial filing has a complete vector index.

    Reuses an existing complete index. Otherwise, downloads the
    filing, extracts its sections, creates hierarchical chunks,
    generates child embeddings, and stores the resulting index.

    Args:
        client: Initialized Qdrant client.
        metadata: Metadata identifying the financial filing.
        embeddings: Embedding model used for document indexing.

    Returns:
        True if the filing was indexed or reindexed.
        False if an existing complete index was reused.

    Raises:
        ValueError: If the filing contains no indexable text.
    """
    if is_filing_indexed(client, metadata):
        return False

    document = load_filing(metadata)
    sections = parse_filing(document)

    parents, children = chunk_filing(sections)

    if not parents or not children:
        raise ValueError("Filing contains no indexable text.")

    vectors = embeddings.embed_documents(
        [child.text for child in children]
    )

    store_filing(
        client=client,
        parents=parents,
        children=children,
        vectors=vectors,
    )

    return True