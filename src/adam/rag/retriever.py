"""Hierarchical retrieval of financial filing context."""

import re

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from adam.config import (
    RAG_CHILD_TOP_K,
    RAG_RETRIEVAL_TOP_K,
)
from adam.rag.document_loader import FilingMetadata
from adam.rag.document_parser import extract_segment_table, segment_table_score
from adam.rag.vector_store import iter_filing_parents, search_filing_chunks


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
    retrieved child chunk. For segment revenue requests, up to eight
    additional source tables per filing may be returned without a
    similarity score.

    Args:
        client: Initialized Qdrant client.
        query: Natural language search query.
        filings: Indexed financial filings belonging to one company.
        embeddings: Embedding model used for indexing and retrieval.
        top_k: Maximum number of semantic parent chunks to return.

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

    # For segment revenue, semantic similarity alone can miss the relevant
    # numeric tables. Supplement it with a bounded, filing-specific table
    # search; prefer complete, reconciled tables over loosely related prose.
    if re.search(r"segment", query, re.I) and re.search(r"revenue|sales", query, re.I):
        for filing in {item.accession_number: item for item in filings}.values():
            candidates = []
            for payload in iter_filing_parents(client, filing):
                text = payload["parent_text"]
                score = segment_table_score(text)
                if score:
                    complete = bool(extract_segment_table(text, filing.report_date))
                    candidates.append((complete, score, payload))
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, payload in candidates[:8]:
                if payload["parent_id"] in seen_parents:
                    continue
                seen_parents.add(payload["parent_id"])
                results.append({
                    "parent_id": payload["parent_id"],
                    "score": None,
                    "retrieval_method": "segment_table",
                    "text": payload["parent_text"],
                    "matched_child_text": payload["child_text"],
                    **{key: payload.get(key) for key in (
                        "ticker", "cik", "accession_number", "form", "report_date",
                        "filing_date", "part", "item", "section", "source",
                    )},
                })

    return results
