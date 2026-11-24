"""Persistent, atomic ticket-request state for GitHub issue creation."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal, TypedDict

LedgerStatus = Literal[
    "awaiting_confirmation",
    "creating",
    "created",
    "uncertain",
    "cancelled",
]

_DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "runtime"
    / "ticket_requests.sqlite3"
)


class TicketRequest(TypedDict):
    request_id: str
    thread_id: str
    status: LedgerStatus
    issue_number: int | None
    issue_url: str | None
    issue_title: str | None
    created_at: str
    updated_at: str


class CreationClaim(TypedDict):
    claimed: bool
    request: TicketRequest


class TicketRequestLedgerError(Exception):
    """Base exception for ticket-ledger failures."""


class TicketRequestNotFoundError(TicketRequestLedgerError):
    """Raised when an operation references an unknown ticket request."""


class TicketRequestConflictError(TicketRequestLedgerError):
    """Raised when a request ID is associated with a different thread."""


class TicketRequestLedger:
    """Store ticket request states and atomically claim creation attempts."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database_path = Path(
            database_path if database_path is not None else _DEFAULT_LEDGER_PATH
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ticket_requests (
                    request_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'awaiting_confirmation',
                        'creating',
                        'created',
                        'uncertain',
                        'cancelled'
                    )),
                    issue_number INTEGER,
                    issue_url TEXT,
                    issue_title TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=30,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _record(row: sqlite3.Row) -> TicketRequest:
        return {
            "request_id": row["request_id"],
            "thread_id": row["thread_id"],
            "status": row["status"],
            "issue_number": row["issue_number"],
            "issue_url": row["issue_url"],
            "issue_title": row["issue_title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _validate_ids(request_id: str, thread_id: str) -> None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("ticket request_id must be a non-empty string.")
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")

    @classmethod
    def _get(
        cls,
        connection: sqlite3.Connection,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        row = connection.execute(
            "SELECT * FROM ticket_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if row is None:
            raise TicketRequestNotFoundError(
                "The ticket request is not recorded."
            )
        if row["thread_id"] != thread_id:
            raise TicketRequestConflictError(
                "The ticket request does not belong to this workflow thread."
            )
        return cls._record(row)

    def ensure_request(
        self,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        """Create an awaiting-confirmation row or return its existing state."""
        self._validate_ids(request_id, thread_id)
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO ticket_requests
                    (request_id, thread_id, status)
                VALUES (?, ?, 'awaiting_confirmation')
                """,
                (request_id, thread_id),
            )
            return self._get(connection, request_id, thread_id)

    def get_request(
        self,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        self._validate_ids(request_id, thread_id)
        with self._connect() as connection:
            return self._get(connection, request_id, thread_id)

    def claim_creation(
        self,
        request_id: str,
        thread_id: str,
    ) -> CreationClaim:
        """Atomically transition one approved request to ``creating``."""
        self._validate_ids(request_id, thread_id)
        with self._transaction() as connection:
            request = self._get(connection, request_id, thread_id)
            if request["status"] != "awaiting_confirmation":
                return {"claimed": False, "request": request}

            connection.execute(
                """
                UPDATE ticket_requests
                SET status = 'creating', updated_at = CURRENT_TIMESTAMP
                WHERE request_id = ?
                  AND thread_id = ?
                  AND status = 'awaiting_confirmation'
                """,
                (request_id, thread_id),
            )
            return {
                "claimed": True,
                "request": self._get(connection, request_id, thread_id),
            }

    def mark_created(
        self,
        request_id: str,
        thread_id: str,
        issue_number: int,
        issue_url: str,
        issue_title: str,
    ) -> TicketRequest:
        self._validate_ids(request_id, thread_id)
        if (
            issue_number <= 0
            or not issue_url.strip()
            or not issue_title.strip()
        ):
            raise ValueError("A valid issue number, URL, and title are required.")

        with self._transaction() as connection:
            request = self._get(connection, request_id, thread_id)
            if request["status"] == "created":
                return request
            if request["status"] != "creating":
                raise TicketRequestLedgerError(
                    "Only a claimed ticket request can be marked created."
                )
            connection.execute(
                """
                UPDATE ticket_requests
                SET status = 'created',
                    issue_number = ?,
                    issue_url = ?,
                    issue_title = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE request_id = ? AND thread_id = ?
                """,
                (
                    issue_number,
                    issue_url,
                    issue_title,
                    request_id,
                    thread_id,
                ),
            )
            return self._get(connection, request_id, thread_id)

    def mark_uncertain(
        self,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        self._validate_ids(request_id, thread_id)
        with self._transaction() as connection:
            request = self._get(connection, request_id, thread_id)
            if request["status"] in {"created", "cancelled"}:
                return request
            connection.execute(
                """
                UPDATE ticket_requests
                SET status = 'uncertain', updated_at = CURRENT_TIMESTAMP
                WHERE request_id = ? AND thread_id = ?
                  AND status IN ('creating', 'uncertain')
                """,
                (request_id, thread_id),
            )
            return self._get(connection, request_id, thread_id)

    def release_creation(
        self,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        """Return a definitely failed request for a new confirmation attempt."""
        self._validate_ids(request_id, thread_id)
        with self._transaction() as connection:
            request = self._get(connection, request_id, thread_id)
            if request["status"] != "creating":
                return request
            connection.execute(
                """
                UPDATE ticket_requests
                SET status = 'awaiting_confirmation',
                    updated_at = CURRENT_TIMESTAMP
                WHERE request_id = ? AND thread_id = ? AND status = 'creating'
                """,
                (request_id, thread_id),
            )
            return self._get(connection, request_id, thread_id)

    def cancel_request(
        self,
        request_id: str,
        thread_id: str,
    ) -> TicketRequest:
        self._validate_ids(request_id, thread_id)
        with self._transaction() as connection:
            request = self._get(connection, request_id, thread_id)
            if request["status"] == "awaiting_confirmation":
                connection.execute(
                    """
                    UPDATE ticket_requests
                    SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP
                    WHERE request_id = ? AND thread_id = ?
                      AND status = 'awaiting_confirmation'
                    """,
                    (request_id, thread_id),
                )
            return self._get(connection, request_id, thread_id)
