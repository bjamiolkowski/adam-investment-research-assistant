"""Persistent conversation memory for ADAM."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


from adam.config import ROOT_DIR


DEFAULT_MEMORY_PATH = ROOT_DIR / "data" / "memory.sqlite"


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


def load_completed_research() -> list[dict]:
    """Load completed research threads from persistent memory."""
    completed = []
    seen = set()

    with open_memory() as checkpointer:
        for record in checkpointer.list(None):
            config = record.config["configurable"]

            if config.get("checkpoint_ns"):
                continue

            thread_id = config["thread_id"]

            if thread_id in seen:
                continue

            seen.add(thread_id)

            result = record.checkpoint.get("channel_values", {})

            if not result.get("research_results"):
                continue

            if not result.get("draft_response"):
                continue

            if any(
                channel.startswith("branch:to:")
                for channel in result
            ):
                continue

            completed.append({
                "thread_id": thread_id,
                "timestamp": record.checkpoint["ts"],
                "result": result,
            })

    return sorted(
        completed,
        key=lambda entry: entry["timestamp"],
    )