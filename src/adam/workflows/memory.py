"""Persistent conversation memory for ADAM."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


DEFAULT_MEMORY_PATH = Path("data/memory.sqlite")


@contextmanager
def open_memory(
    database_path: str | Path = DEFAULT_MEMORY_PATH,
) -> Iterator[SqliteSaver]:
    """Open persistent SQLite checkpoint storage.

    Args:
        database_path: Path to the SQLite database.

    Yields:
        Checkpoint storage for persistent conversation state.
    """
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("adam.agents.supervisor_agent", "ResearchPlan"),
        ],
    )

    with closing(
        sqlite3.connect(path, check_same_thread=False)
    ) as connection:
        yield SqliteSaver(connection, serde=serializer)