import sqlite3
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.ticket_creation_agent import TicketCreationAgent
from app.services.github_issues_service import (
    GitHubAPIError,
    GitHubAuthenticationError,
    GitHubRequestTimeoutError,
)
from app.services.ticket_request_ledger import TicketRequestLedger
from app.workflow.checkpointing import create_sqlite_checkpointer
from app.workflow.smartdesk_workflow import build_smartdesk_workflow

_QUESTION = "Please create a support ticket."
_PREPARED_TICKET = {
    "title": "VPN connection failure",
    "body": "The VPN disconnects during sign-in.\n\nCategory: Network",
    "employee_email": "employee@example.com",
    "category": "Network",
    "priority": None,
}
_CREATED_RESULT = {
    "status": "created",
    "success": True,
    "issue": {
        "number": 42,
        "url": "https://github.com/example/support/issues/42",
        "title": "VPN connection failure",
    },
    "error": None,
}


def graph_config(thread_id="ticket-test"):
    return {"configurable": {"thread_id": thread_id}}


@pytest.fixture
def workflow_factory(tmp_path):
    ledger_number = 0

    def factory(ticket_agent, *, checkpointer=None, ledger_path=None):
        nonlocal ledger_number
        if ledger_path is None:
            ledger_number += 1
            ledger_path = tmp_path / f"ticket-ledger-{ledger_number}.sqlite3"
        return build_smartdesk_workflow(
            it_agent=Mock(),
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=checkpointer or MemorySaver(),
            ticket_ledger=TicketRequestLedger(ledger_path),
        )

    return factory


def create_ticket_agent():
    ticket_agent = Mock()
    ticket_agent.prepare_ticket.return_value = _PREPARED_TICKET
    ticket_agent.create_ticket.return_value = _CREATED_RESULT
    ticket_agent.reconcile_ticket.return_value = None
    return ticket_agent


def full_ticket_input():
    return {
        "question": _QUESTION,
        "employee_email": "employee@example.com",
        "issue_summary": "VPN connection failure",
        "issue_description": "The VPN disconnects during sign-in.",
        "category": "Network",
    }


def pause_for_confirmation(workflow, *, thread_id="ticket-test"):
    return workflow.invoke(
        full_ticket_input(),
        config=graph_config(thread_id),
    )


def interrupt_value(result):
    interrupts = result.get("__interrupt__", ())
    assert interrupts
    return interrupts[0].value


@pytest.mark.parametrize(
    ("provided", "expected_missing"),
    [
        (
            {
                "issue_summary": "VPN connection failure",
                "issue_description": "The VPN disconnects.",
            },
            "employee_email",
        ),
        (
            {
                "employee_email": "employee@example.com",
                "issue_description": "The VPN disconnects.",
            },
            "issue_summary",
        ),
        (
            {
                "employee_email": "employee@example.com",
                "issue_summary": "VPN connection failure",
            },
            "issue_description",
        ),
    ],
)
def test_missing_ticket_information_pauses_and_requests_missing_field(
    provided, expected_missing, workflow_factory
):
    workflow = workflow_factory(create_ticket_agent())
    result = workflow.invoke(
        {"question": _QUESTION, **provided},
        config=graph_config(f"missing-{expected_missing}"),
    )

    details_request = interrupt_value(result)
    assert details_request["kind"] == "ticket_details"
    assert expected_missing in details_request["missing_fields"]
    assert result["ticket_creation_status"] == "collecting"


def test_ticket_request_clears_stale_escalation_answer(workflow_factory):
    workflow = workflow_factory(create_ticket_agent())

    result = workflow.invoke(
        {
            "question": _QUESTION,
            "answer": "Escalation accepted.",
            "escalation_status": "hand_off_ready",
            "escalation_decision": "accepted",
        },
        config=graph_config("ticket-clears-escalation-answer"),
    )

    interrupt_value(result)
    assert result["answer"] == ""
    assert result["ticket_creation_status"] == "collecting"


def test_ticket_preview_is_exact_and_pauses_before_creation(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)

    result = pause_for_confirmation(workflow)

    confirmation = interrupt_value(result)
    assert confirmation["kind"] == "ticket_confirmation"
    assert confirmation["preview"] == {
        "title": "VPN connection failure",
        "body": (
            "Employee email: employee@example.com\n\n"
            "Issue description:\n"
            "The VPN disconnects during sign-in.\n\n"
            "Category: Network"
        ),
    }
    assert result["ticket_creation_status"] == "awaiting_confirmation"
    ticket_agent.create_ticket.assert_not_called()


def test_confirmation_pauses_then_resumes_and_creates_once(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)

    paused = pause_for_confirmation(workflow, thread_id="approval-resume")
    assert interrupt_value(paused)["kind"] == "ticket_confirmation"
    ticket_agent.create_ticket.assert_not_called()

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("approval-resume"),
    )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 42
    assert "issue #42" in result["answer"].casefold()
    ticket_agent.create_ticket.assert_called_once()
    assert ticket_agent.create_ticket.call_args.args == (_PREPARED_TICKET,)
    assert ticket_agent.create_ticket.call_args.kwargs["confirmed"] is True
    assert ticket_agent.create_ticket.call_args.kwargs["request_id"]


def test_created_ticket_is_associated_with_employee_email(
    workflow_factory,
    tmp_path,
):
    ledger_path = tmp_path / "ticket-email-association.sqlite3"
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)
    paused = pause_for_confirmation(workflow, thread_id="email-association")

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("email-association"),
    )

    matches = TicketRequestLedger(ledger_path).list_created_for_employee(
        "EMPLOYEE@example.com"
    )
    assert result["ticket_creation_status"] == "created"
    assert len(matches) == 1
    assert matches[0]["issue_number"] == 42


def test_rejection_cancels_without_calling_github(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-rejection")

    result = workflow.invoke(
        Command(resume="no"),
        config=graph_config("ticket-rejection"),
    )

    assert result["ticket_creation_status"] == "cancelled"
    assert "no github issue was created" in result["answer"].casefold()
    ticket_agent.create_ticket.assert_not_called()


def test_unclear_confirmation_asks_again_before_any_creation(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-unclear")

    clarified = workflow.invoke(
        Command(resume="maybe"),
        config=graph_config("ticket-unclear"),
    )

    clarification = interrupt_value(clarified)
    assert "explicitly yes" in clarification["message"]
    assert "no to cancel" in clarification["message"]
    ticket_agent.create_ticket.assert_not_called()

    result = workflow.invoke(
        Command(resume="no"),
        config=graph_config("ticket-unclear"),
    )

    assert result["ticket_creation_status"] == "cancelled"
    ticket_agent.create_ticket.assert_not_called()


def test_replaying_completed_ticket_request_does_not_create_duplicate(
    workflow_factory,
):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-dedup")
    workflow.invoke(
        Command(resume="yes"),
        config=graph_config("ticket-dedup"),
    )

    result = workflow.invoke(
        {"question": _QUESTION},
        config=graph_config("ticket-dedup"),
    )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 42
    ticket_agent.create_ticket.assert_called_once()


@pytest.mark.parametrize(
    ("status", "expected_answer"),
    [
        ("creating", "marked as being created"),
        ("uncertain", "reconciliation is required"),
        ("cancelled", "cancelled"),
    ],
)
def test_replaying_non_retryable_request_state_does_not_create(
    status, expected_answer, workflow_factory, tmp_path
):
    request_id = f"replay-{status}"
    thread_id = f"thread-{status}"
    ledger_path = tmp_path / f"{status}.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ledger.ensure_request(request_id, thread_id)
    if status == "creating":
        assert ledger.claim_creation(request_id, thread_id)["claimed"]
    elif status == "uncertain":
        assert ledger.claim_creation(request_id, thread_id)["claimed"]
        ledger.mark_uncertain(request_id, thread_id)
    elif status == "cancelled":
        ledger.cancel_request(request_id, thread_id)

    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)
    result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == status
    assert expected_answer in result["answer"]
    ticket_agent.create_ticket.assert_not_called()


def test_stale_creating_request_recovers_existing_issue_from_marker(
    workflow_factory, tmp_path
):
    request_id = "stale-request"
    thread_id = "stale-thread"
    ledger_path = tmp_path / "stale-request.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ledger.ensure_request(request_id, thread_id)
    assert ledger.claim_creation(request_id, thread_id)["claimed"]
    with sqlite3.connect(ledger_path) as connection:
        connection.execute(
            """
            UPDATE ticket_requests
            SET updated_at = datetime('now', '-5 minutes')
            WHERE request_id = ?
            """,
            (request_id,),
        )

    ticket_agent = create_ticket_agent()
    ticket_agent.reconcile_ticket.return_value = _CREATED_RESULT["issue"]
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)

    result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"] == _CREATED_RESULT["issue"]
    assert ledger.get_request(request_id, thread_id)["status"] == "created"
    ticket_agent.reconcile_ticket.assert_called_once_with(request_id)
    ticket_agent.create_ticket.assert_not_called()


def test_stale_creating_request_without_marker_stays_uncertain_and_does_not_retry(
    workflow_factory, tmp_path
):
    request_id = "stale-missing-marker"
    thread_id = "stale-missing-marker-thread"
    ledger_path = tmp_path / "stale-missing-marker.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ledger.ensure_request(request_id, thread_id)
    ledger.claim_creation(request_id, thread_id)
    with sqlite3.connect(ledger_path) as connection:
        connection.execute(
            """
            UPDATE ticket_requests
            SET updated_at = datetime('now', '-5 minutes')
            WHERE request_id = ?
            """,
            (request_id,),
        )

    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)

    result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "uncertain"
    assert "no retry was attempted" in result["answer"].casefold()
    assert ledger.get_request(request_id, thread_id)["status"] == "uncertain"
    ticket_agent.reconcile_ticket.assert_called_once_with(request_id)
    ticket_agent.create_ticket.assert_not_called()


def test_reconciliation_failure_is_logged_and_remains_uncertain(
    workflow_factory, tmp_path, caplog
):
    request_id = "reconcile-error"
    thread_id = "reconcile-error-thread"
    ledger_path = tmp_path / "reconcile-error.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ledger.ensure_request(request_id, thread_id)
    ledger.claim_creation(request_id, thread_id)
    ledger.mark_uncertain(request_id, thread_id)

    ticket_agent = create_ticket_agent()
    ticket_agent.reconcile_ticket.side_effect = RuntimeError("private failure")
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)

    result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    assert "private failure" not in caplog.text
    assert ledger.get_request(request_id, thread_id)["status"] == "uncertain"
    ticket_agent.create_ticket.assert_not_called()


def test_claimed_request_replay_before_post_does_not_invoke_agent(
    workflow_factory, tmp_path
):
    thread_id = "claimed-before-post-thread"
    ledger_path = tmp_path / "claimed-before-post.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)

    paused = pause_for_confirmation(workflow, thread_id=thread_id)
    request_id = interrupt_value(paused)["ticket_request_id"]
    claim = ledger.claim_creation(request_id, thread_id)
    assert claim["claimed"] is True

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "creating"
    assert "marked as being created" in result["answer"]
    assert "reconcile" in result["answer"]
    ticket_agent.create_ticket.assert_not_called()


def test_replaying_created_ledger_state_returns_existing_issue(
    workflow_factory, tmp_path
):
    request_id = "replay-created"
    thread_id = "thread-created"
    ledger_path = tmp_path / "created.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ledger.ensure_request(request_id, thread_id)
    assert ledger.claim_creation(request_id, thread_id)["claimed"]
    ledger.mark_created(
        request_id,
        thread_id,
        42,
        "https://github.com/example/support/issues/42",
        "VPN connection failure",
    )

    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)
    result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "created"
    assert "issues/42" in result["answer"]
    ticket_agent.create_ticket.assert_not_called()


def test_paused_checkpoint_with_missing_ledger_fails_closed(
    workflow_factory, tmp_path
):
    checkpointer = MemorySaver()
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(
        ticket_agent,
        checkpointer=checkpointer,
        ledger_path=tmp_path / "original-ledger.sqlite3",
    )
    paused = pause_for_confirmation(
        workflow,
        thread_id="missing-ledger-resume",
    )
    request_id = interrupt_value(paused)["ticket_request_id"]

    restarted_workflow = workflow_factory(
        ticket_agent,
        checkpointer=checkpointer,
        ledger_path=tmp_path / "empty-ledger.sqlite3",
    )
    result = restarted_workflow.invoke(
        Command(resume="yes"),
        config=graph_config("missing-ledger-resume"),
    )

    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    ticket_agent.create_ticket.assert_not_called()


def test_ledger_created_while_checkpoint_waits_returns_stored_issue(
    workflow_factory, tmp_path
):
    thread_id = "ledger-ahead-of-checkpoint"
    ledger_path = tmp_path / "ledger-ahead.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(
        ticket_agent,
        checkpointer=MemorySaver(),
        ledger_path=ledger_path,
    )
    paused = pause_for_confirmation(workflow, thread_id=thread_id)
    request_id = interrupt_value(paused)["ticket_request_id"]

    assert ledger.claim_creation(request_id, thread_id)["claimed"]
    ledger.mark_created(
        request_id,
        thread_id,
        84,
        "https://github.com/example/support/issues/84",
        "VPN connection failure",
    )

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config(thread_id),
    )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 84
    assert "issues/84" in result["answer"]
    ticket_agent.create_ticket.assert_not_called()


@pytest.mark.parametrize("stale_ledger_status", ["missing", "awaiting_confirmation"])
def test_created_checkpoint_with_stale_ledger_requires_reconciliation(
    stale_ledger_status, workflow_factory, tmp_path
):
    thread_id = f"created-checkpoint-{stale_ledger_status}"
    checkpoint = MemorySaver()
    ticket_agent = create_ticket_agent()
    original_ledger_path = tmp_path / f"original-{stale_ledger_status}.sqlite3"
    workflow = workflow_factory(
        ticket_agent,
        checkpointer=checkpoint,
        ledger_path=original_ledger_path,
    )

    pause_for_confirmation(workflow, thread_id=thread_id)
    created = workflow.invoke(
        Command(resume="yes"),
        config=graph_config(thread_id),
    )
    request_id = created["ticket_request_id"]
    assert created["ticket_creation_status"] == "created"

    stale_ledger_path = tmp_path / f"stale-{stale_ledger_status}.sqlite3"
    stale_ledger = TicketRequestLedger(stale_ledger_path)
    if stale_ledger_status == "awaiting_confirmation":
        stale_ledger.ensure_request(request_id, thread_id)

    replay_workflow = workflow_factory(
        ticket_agent,
        checkpointer=checkpoint,
        ledger_path=stale_ledger_path,
    )
    replay = replay_workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config(thread_id),
    )

    assert replay["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in replay["answer"].casefold()
    ticket_agent.create_ticket.assert_called_once()


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"configurable": {}},
        {"configurable": {"thread_id": ""}},
        {"configurable": {"thread_id": "  "}},
    ],
)
def test_missing_or_empty_thread_id_is_rejected(workflow_factory, config):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)

    with pytest.raises(ValueError, match="thread_id"):
        workflow.invoke(
            full_ticket_input(),
            config=config,
        )

    ticket_agent.create_ticket.assert_not_called()


def test_resume_requires_original_thread_id(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)
    paused = pause_for_confirmation(workflow, thread_id="original-thread")
    request_id = interrupt_value(paused)["ticket_request_id"]

    wrong_thread_resume = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("different-thread"),
    )
    assert wrong_thread_resume["intent"] == "clarify"
    assert wrong_thread_resume.get("ticket_creation_status") != "created"

    wrong_thread_result = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=graph_config("different-thread"),
    )
    assert wrong_thread_result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in wrong_thread_result["answer"].casefold()
    ticket_agent.create_ticket.assert_not_called()

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("original-thread"),
    )
    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "created"
    ticket_agent.prepare_ticket.assert_called_once()
    ticket_agent.create_ticket.assert_called_once()


def test_duplicate_confirmation_does_not_create_second_issue(workflow_factory):
    ticket_agent = create_ticket_agent()
    workflow = workflow_factory(ticket_agent)
    paused = pause_for_confirmation(workflow, thread_id="duplicate-confirmation")
    config = graph_config("duplicate-confirmation")
    request_id = interrupt_value(paused)["ticket_request_id"]

    result = workflow.invoke(Command(resume="yes"), config=config)
    assert result["ticket_creation_status"] == "created"

    try:
        workflow.invoke(Command(resume="yes"), config=config)
    except (ValueError, KeyError):
        pass

    replay = workflow.invoke(
        {"question": _QUESTION, "ticket_request_id": request_id},
        config=config,
    )
    assert replay["ticket_creation_status"] == "created"
    ticket_agent.create_ticket.assert_called_once()


def test_application_restart_recovers_paused_ticket(tmp_path):
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    ledger_path = tmp_path / "ledger.sqlite3"
    thread_id = "restart-thread"
    ticket_agent = create_ticket_agent()

    first_saver = create_sqlite_checkpointer(checkpoint_path)
    first_workflow = build_smartdesk_workflow(
        it_agent=Mock(),
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=first_saver,
        ticket_ledger=TicketRequestLedger(ledger_path),
    )
    paused = pause_for_confirmation(first_workflow, thread_id=thread_id)
    request_id = interrupt_value(paused)["ticket_request_id"]
    first_saver.close()

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        restarted_workflow = build_smartdesk_workflow(
            it_agent=Mock(),
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=second_saver,
            ticket_ledger=TicketRequestLedger(ledger_path),
        )
        result = restarted_workflow.invoke(
            Command(resume="yes"),
            config=graph_config(thread_id),
        )
    finally:
        second_saver.close()

    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "created"
    ticket_agent.prepare_ticket.assert_called_once()
    ticket_agent.create_ticket.assert_called_once()

    third_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        replay_workflow = build_smartdesk_workflow(
            it_agent=Mock(),
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=third_saver,
            ticket_ledger=TicketRequestLedger(ledger_path),
        )
        replay = replay_workflow.invoke(
            {"question": _QUESTION, "ticket_request_id": request_id},
            config=graph_config(thread_id),
        )
    finally:
        third_saver.close()

    assert replay["ticket_creation_status"] == "created"
    assert replay["ticket_result"]["issue"]["number"] == 42
    assert replay["ticket_result"]["issue"]["url"] == _CREATED_RESULT["issue"]["url"]
    ticket_agent.prepare_ticket.assert_called_once()
    ticket_agent.create_ticket.assert_called_once()


def test_application_restart_with_creating_request_does_not_recreate(tmp_path):
    checkpoint_path = tmp_path / "creating-checkpoints.sqlite3"
    ledger_path = tmp_path / "creating-ledger.sqlite3"
    thread_id = "restart-creating-thread"
    ledger = TicketRequestLedger(ledger_path)
    ticket_agent = create_ticket_agent()

    first_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        first_workflow = build_smartdesk_workflow(
            it_agent=Mock(),
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=first_saver,
            ticket_ledger=ledger,
        )
        paused = pause_for_confirmation(first_workflow, thread_id=thread_id)
        request_id = interrupt_value(paused)["ticket_request_id"]

        claim = ledger.claim_creation(request_id, thread_id)
        assert claim["claimed"] is True
    finally:
        first_saver.close()

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        restarted_workflow = build_smartdesk_workflow(
            it_agent=Mock(),
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=second_saver,
            ticket_ledger=ledger,
        )
        result = restarted_workflow.invoke(
            Command(resume="yes"),
            config=graph_config(thread_id),
        )
    finally:
        second_saver.close()

    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "creating"
    assert "marked as being created" in result["answer"]
    assert "reconcile" in result["answer"]
    ticket_agent.create_ticket.assert_not_called()


def test_agent_error_returns_safe_failure(workflow_factory):
    ticket_agent = create_ticket_agent()
    ticket_agent.create_ticket.side_effect = RuntimeError("secret-token")
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-agent-error")

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("ticket-agent-error"),
    )

    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    assert "secret-token" not in result["answer"]


def test_github_api_error_returns_safe_failure(workflow_factory):
    github_service = Mock()
    github_service.create_issue.side_effect = GitHubAPIError(
        "request contained secret-token"
    )
    ticket_agent = TicketCreationAgent(github_service)
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-api-error")

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("ticket-api-error"),
    )

    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    assert "secret-token" not in result["answer"]
    github_service.create_issue.assert_called_once()


def test_failed_ticket_releases_ledger_for_new_confirmation(
    workflow_factory, tmp_path
):
    github_service = Mock()
    github_service.create_issue.side_effect = GitHubAuthenticationError(
        "request contained secret-token"
    )
    ticket_agent = TicketCreationAgent(github_service)
    ledger_path = tmp_path / "failed-ticket-ledger.sqlite3"
    workflow = workflow_factory(ticket_agent, ledger_path=ledger_path)
    paused = pause_for_confirmation(
        workflow,
        thread_id="failed-ticket-recovery",
    )

    workflow.invoke(
        Command(resume="yes"),
        config=graph_config("failed-ticket-recovery"),
    )

    record = TicketRequestLedger(ledger_path).get_request(
        paused["ticket_request_id"],
        "failed-ticket-recovery",
    )
    assert record["status"] == "awaiting_confirmation"
    github_service.create_issue.assert_called_once()


def test_timeout_is_uncertain_and_never_blindly_retried(workflow_factory):
    github_service = Mock()
    github_service.create_issue.side_effect = GitHubRequestTimeoutError(
        "timeout contains secret-token"
    )
    ticket_agent = TicketCreationAgent(github_service)
    workflow = workflow_factory(ticket_agent)
    pause_for_confirmation(workflow, thread_id="ticket-timeout")

    result = workflow.invoke(
        Command(resume="yes"),
        config=graph_config("ticket-timeout"),
    )

    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    assert "secret-token" not in result["answer"]
    github_service.create_issue.assert_called_once()

    replay = workflow.invoke(
        {"question": _QUESTION},
        config=graph_config("ticket-timeout"),
    )

    assert replay["ticket_creation_status"] == "uncertain"
    github_service.create_issue.assert_called_once()


def test_missing_rag_evidence_does_not_automatically_create_ticket():
    it_agent = Mock()
    it_agent.answer.return_value = {
        "answer": "I could not find sufficiently relevant information.",
        "sources": [],
    }
    ticket_agent = create_ticket_agent()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config("no-rag-escalation"),
    )

    assert result["intent"] == "it"
    assert result["sources"] == []
    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()
