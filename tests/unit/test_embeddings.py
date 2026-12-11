"""Unit tests for embedding model initialization."""

from unittest.mock import Mock

from adam.rag import embeddings


def test_create_embeddings(monkeypatch):
    mock_embeddings = Mock()

    monkeypatch.setattr(
        embeddings,
        "OpenAIEmbeddings",
        mock_embeddings,
    )

    result = embeddings.create_embeddings()

    mock_embeddings.assert_called_once_with(
        model=embeddings.DEFAULT_EMBEDDING_MODEL,
    )

    assert result is mock_embeddings.return_value