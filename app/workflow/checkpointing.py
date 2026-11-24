"""File-backed SQLite checkpointing for the synchronous SmartDesk workflow."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

_DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "runtime"
    / "workflow_checkpoints.sqlite3"
)


class ManagedSqliteSaver(SqliteSaver):
    """A synchronous SQLite saver with an explicit connection lifecycle."""

    def __init__(self, path: str | Path) -> None:
        database_path = Path(path)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(database_path),
            timeout=30,
            check_same_thread=False,
        )
        connection.execute("PRAGMA busy_timeout = 30000")
        super().__init__(connection)
        self.setup()

    def close(self) -> None:
        self.conn.close()


def create_sqlite_checkpointer(
    path: str | Path | None = None,
) -> ManagedSqliteSaver:
    """Open a durable SQLite saver; the caller must close it at shutdown."""
    return ManagedSqliteSaver(
        path if path is not None else _DEFAULT_CHECKPOINT_PATH
    )
