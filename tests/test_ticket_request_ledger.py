import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app.services.ticket_request_ledger import (
    TicketRequestConflictError,
    TicketRequestLedger,
)


def test_request_lifecycle_persists_issue_result(tmp_path):
    database_path = tmp_path / "ticket-ledger.sqlite3"
    ledger = TicketRequestLedger(database_path)

    record = ledger.ensure_request("request-1", "thread-1")
    assert record["status"] == "awaiting_confirmation"

    claim = ledger.claim_creation("request-1", "thread-1")
    assert claim["claimed"] is True
    assert claim["request"]["status"] == "creating"

    created = ledger.mark_created(
        "request-1",
        "thread-1",
        13,
        "https://github.com/example/support/issues/13",
        "VPN access",
    )
    reopened = TicketRequestLedger(database_path).get_request(
        "request-1",
        "thread-1",
    )

    assert created["status"] == "created"
    assert reopened == created
    assert reopened["issue_number"] == 13
    assert reopened["issue_url"].endswith("/13")


@pytest.mark.parametrize(
    "status",
    ["creating", "created", "uncertain", "cancelled"],
)
def test_only_awaiting_request_can_be_claimed(status, tmp_path):
    ledger = TicketRequestLedger(tmp_path / f"{status}.sqlite3")
    ledger.ensure_request("request-1", "thread-1")

    if status == "cancelled":
        ledger.cancel_request("request-1", "thread-1")
    elif status != "awaiting_confirmation":
        ledger.claim_creation("request-1", "thread-1")
    if status == "created":
        ledger.mark_created(
            "request-1",
            "thread-1",
            1,
            "https://github.com/example/support/issues/1",
            "Test issue",
        )
    elif status == "uncertain":
        ledger.mark_uncertain("request-1", "thread-1")

    claim = ledger.claim_creation("request-1", "thread-1")

    assert claim["claimed"] is False
    assert claim["request"]["status"] == status


def test_concurrent_claims_allow_exactly_one_creator(tmp_path):
    database_path = tmp_path / "concurrent.sqlite3"
    ledger = TicketRequestLedger(database_path)
    ledger.ensure_request("request-1", "thread-1")
    barrier = Barrier(2)

    def claim():
        concurrent_ledger = TicketRequestLedger(database_path)
        barrier.wait()
        return concurrent_ledger.claim_creation("request-1", "thread-1")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: claim(), range(2)))

    assert sum(result["claimed"] for result in results) == 1
    assert {
        result["request"]["status"] for result in results
    } == {"creating"}


def test_concurrent_claims_for_different_requests_are_independent(tmp_path):
    database_path = tmp_path / "concurrent-independent.sqlite3"
    ledger = TicketRequestLedger(database_path)
    ledger.ensure_request("request-a", "thread-a")
    ledger.ensure_request("request-b", "thread-b")
    barrier = Barrier(2)

    def claim(request_id, thread_id):
        concurrent_ledger = TicketRequestLedger(database_path)
        barrier.wait()
        return concurrent_ledger.claim_creation(request_id, thread_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(claim, "request-a", "thread-a")
        second = executor.submit(claim, "request-b", "thread-b")
        results = [first.result(), second.result()]

    assert all(result["claimed"] for result in results)
    assert {
        result["request"]["request_id"] for result in results
    } == {"request-a", "request-b"}


def test_request_id_cannot_be_reused_by_another_thread(tmp_path):
    ledger = TicketRequestLedger(tmp_path / "thread-association.sqlite3")
    ledger.ensure_request("request-1", "thread-original")

    with pytest.raises(TicketRequestConflictError):
        ledger.ensure_request("request-1", "thread-other")

    with pytest.raises(TicketRequestConflictError):
        ledger.claim_creation("request-1", "thread-other")


def test_creation_staleness_uses_updated_at_and_rejects_invalid_grace(tmp_path):
    database_path = tmp_path / "stale-creation.sqlite3"
    ledger = TicketRequestLedger(database_path)
    ledger.ensure_request("request-1", "thread-1")
    ledger.claim_creation("request-1", "thread-1")

    assert ledger.is_creation_stale("request-1", "thread-1") is False
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            UPDATE ticket_requests
            SET updated_at = datetime('now', '-5 minutes')
            WHERE request_id = ?
            """,
            ("request-1",),
        )

    assert ledger.is_creation_stale("request-1", "thread-1") is True
    with pytest.raises(ValueError, match="non-negative integer"):
        ledger.is_creation_stale("request-1", "thread-1", -1)


def test_reconciliation_can_mark_uncertain_request_created(tmp_path):
    ledger = TicketRequestLedger(tmp_path / "uncertain-recovery.sqlite3")
    ledger.ensure_request("request-1", "thread-1")
    ledger.claim_creation("request-1", "thread-1")
    ledger.mark_uncertain("request-1", "thread-1")

    created = ledger.mark_created(
        "request-1",
        "thread-1",
        27,
        "https://github.com/example/support/issues/27",
        "Recovered issue",
    )

    assert created["status"] == "created"
    assert created["issue_number"] == 27
    assert created["issue_url"].endswith("/27")


def test_email_lookup_returns_only_created_tickets_and_normalizes_email(tmp_path):
    ledger = TicketRequestLedger(tmp_path / "email-lookup.sqlite3")
    for request_id, thread_id, email in (
        ("created-1", "thread-1", "Employee@example.com"),
        ("created-2", "thread-2", "employee@example.com"),
        ("pending", "thread-3", "employee@example.com"),
    ):
        ledger.ensure_request(request_id, thread_id)
        if request_id != "pending":
            ledger.claim_creation(request_id, thread_id)
            ledger.mark_created(
                request_id,
                thread_id,
                int(request_id[-1]) + 40,
                f"https://github.com/example/support/issues/{int(request_id[-1]) + 40}",
                f"Issue {request_id}",
                email,
            )

    matches = ledger.list_created_for_employee(" EMPLOYEE@example.com ")

    assert len(matches) == 2
    assert {record["request_id"] for record in matches} == {
        "created-1",
        "created-2",
    }
    assert all(record["employee_email"] == "employee@example.com" for record in matches)


def test_ledger_migrates_existing_database_without_email_column(tmp_path):
    database_path = tmp_path / "legacy-ledger.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE ticket_requests (
                request_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                status TEXT NOT NULL,
                issue_number INTEGER,
                issue_url TEXT,
                issue_title TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO ticket_requests
                (request_id, thread_id, status, issue_number, issue_url, issue_title)
            VALUES ('legacy', 'thread-legacy', 'created', 9, 'https://example/9', 'Legacy')
            """
        )

    ledger = TicketRequestLedger(database_path)

    legacy = ledger.get_request("legacy", "thread-legacy")
    assert legacy["employee_email"] is None
    assert ledger.list_created_for_employee("employee@example.com") == []
