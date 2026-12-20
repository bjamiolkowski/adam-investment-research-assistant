"""Embedding model initialization for financial document retrieval."""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from adam.config import DEFAULT_EMBEDDING_MODEL, public_demo_enabled, provider_api_key


def create_embeddings() -> Embeddings:
    """Initialize the embedding model used by the RAG pipeline.

    Returns:
        Configured embedding model for document indexing
        and semantic retrieval.
    """
    if public_demo_enabled():
        return OpenAIEmbeddings(
            model=DEFAULT_EMBEDDING_MODEL,
            api_key=provider_api_key("OPENAI_API_KEY"),
            base_url="https://api.openai.com/v1",
        )
    return OpenAIEmbeddings(
        model=DEFAULT_EMBEDDING_MODEL,
    )