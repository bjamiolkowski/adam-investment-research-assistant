"""Hierarchical retrieval of financial filing context."""

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from adam.config import (
    RAG_CHILD_TOP_K,
    RAG_RETRIEVAL_TOP_K,
)
from adam.rag.document_loader import FilingMetadata
from adam.rag.vector_store import search_filing_chunks


def retrieve_filing_context(
    client: QdrantClient,
    query: str,
    filings: list[FilingMetadata],
    embeddings: Embeddings,
    top_k: int = RAG_RETRIEVAL_TOP_K,
) -> list[dict]:
    """Retrieve relevant parent chunks from indexed financial filings.

    Searches child embeddings across the selected filings,
    ranks results by similarity, and returns unique parent
    chunks with their source metadata.

    Each parent's score corresponds to its highest-scoring
    retrieved child chunk.

    Args:
        client: Initialized Qdrant client.
        query: Natural language search query.
        filings: Indexed financial filings belonging to one company.
        embeddings: Embedding model used for indexing and retrieval.
        top_k: Maximum number of parent chunks to return.

    Returns:
        Ranked parent chunks with matching child text,
        similarity scores, and financial filing metadata.

    Raises:
        ValueError: If the query, retrieval limit, or filing
            selection is invalid.
        RuntimeError: If retrieved index data is missing.
    """
    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("Top k must be greater than zero.")

    if not filings:
        return []

    cik = filings[0].cik

    if any(filing.cik != cik for filing in filings):
        raise ValueError("Filings must belong to the same company.")

    accession_numbers = sorted({
        filing.accession_number
        for filing in filings
    })

    query_vector = embeddings.embed_query(query)

    matches = search_filing_chunks(
        client=client,
        query_vector=query_vector,
        cik=cik,
        accession_numbers=accession_numbers,
        limit=max(RAG_CHILD_TOP_K, top_k),
    )

    ranked_matches = sorted(
        matches,
        key=lambda match: match.score,
        reverse=True,
    )

    results: list[dict] = []
    seen_parents: set[str] = set()

    for match in ranked_matches:
        payload = match.payload

        if not payload:
            raise RuntimeError("Retrieved chunk has no payload.")

        parent_id = payload["parent_id"]

        if parent_id in seen_parents:
            continue

        seen_parents.add(parent_id)

        results.append({
            "parent_id": parent_id,
            "score": float(match.score),
            "text": payload["parent_text"],
            "matched_child_text": payload["child_text"],
            "ticker": payload["ticker"],
            "cik": payload["cik"],
            "accession_number": payload["accession_number"],
            "form": payload["form"],
            "report_date": payload["report_date"],
            "filing_date": payload["filing_date"],
            "part": payload["part"],
            "item": payload["item"],
            "section": payload["section"],
            "source": payload["source"],
        })

        if len(results) >= top_k:
            break

    return results