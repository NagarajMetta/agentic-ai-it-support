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


def test_request_id_cannot_be_reused_by_another_thread(tmp_path):
    ledger = TicketRequestLedger(tmp_path / "thread-association.sqlite3")
    ledger.ensure_request("request-1", "thread-original")

    with pytest.raises(TicketRequestConflictError):
        ledger.ensure_request("request-1", "thread-other")

    with pytest.raises(TicketRequestConflictError):
        ledger.claim_creation("request-1", "thread-other")
