"""Hierarchical text chunking for financial filings."""

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter

from adam.config import (
    RAG_CHILD_CHUNK_OVERLAP,
    RAG_CHILD_CHUNK_SIZE,
    RAG_PARENT_CHUNK_OVERLAP,
    RAG_PARENT_CHUNK_SIZE,
)
from adam.rag.document_loader import FilingMetadata
from adam.rag.document_parser import FilingSection


@dataclass(frozen=True)
class ParentChunk:
    """Parent text chunk with financial filing metadata."""

    parent_id: str
    metadata: FilingMetadata
    source: str
    part: str | None
    item: str | None
    section: str
    text: str


@dataclass(frozen=True)
class ChildChunk:
    """Searchable text chunk linked to its parent."""

    child_id: str
    parent_id: str
    text: str


def chunk_filing(
    sections: list[FilingSection],
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Split financial filing sections into hierarchical text chunks.

    Each section is split into parent chunks, which are further
    divided into smaller child chunks for semantic retrieval.
    Chunk identifiers are deterministic for the same filing,
    section ordering, and chunking configuration.

    Args:
        sections: Ordered text sections from a single financial
            filing.

    Returns:
        Tuple containing parent chunks and their associated
        child chunks.
    """
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_PARENT_CHUNK_SIZE,
        chunk_overlap=RAG_PARENT_CHUNK_OVERLAP,
        length_function=len,
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHILD_CHUNK_SIZE,
        chunk_overlap=RAG_CHILD_CHUNK_OVERLAP,
        length_function=len,
    )

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for section_index, section in enumerate(sections):
        parent_texts = parent_splitter.split_text(section.text)

        for parent_index, parent_text in enumerate(parent_texts):
            parent_key = (
                f"{section.metadata.cik}:"
                f"{section.metadata.accession_number}:"
                f"{section_index}:{parent_index}"
            )

            parent_id = str(uuid5(NAMESPACE_URL, parent_key))

            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    metadata=section.metadata,
                    source=section.source,
                    part=section.part,
                    item=section.item,
                    section=section.section,
                    text=parent_text,
                )
            )

            child_texts = child_splitter.split_text(parent_text)

            for child_index, child_text in enumerate(child_texts):
                child_id = str(
                    uuid5(
                        NAMESPACE_URL,
                        f"{parent_id}:{child_index}",
                    )
                )

                children.append(
                    ChildChunk(
                        child_id=child_id,
                        parent_id=parent_id,
                        text=child_text,
                    )
                )

    return parents, children