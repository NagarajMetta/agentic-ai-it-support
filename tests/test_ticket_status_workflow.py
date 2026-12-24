import logging
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.ticket_creation_agent import TicketCreationAgent
from app.observability import get_observability
from app.services.github_issues_service import (
    GitHubAPIError,
    GitHubRequestTimeoutError,
)
from app.services.ticket_request_ledger import TicketRequestLedger
from app.workflow.checkpointing import create_sqlite_checkpointer
from app.workflow.router import route_intent
from app.workflow.smartdesk_workflow import build_smartdesk_workflow

_EMAIL = "employee@example.com"
_AUTH_EMAIL = "employee@example.com"
_QUESTION = "What is the status of my ticket?"


def graph_config(thread_id, *, authenticated_email=_AUTH_EMAIL):
    configurable = {"thread_id": thread_id}
    if authenticated_email is not None:
        configurable["authenticated_email"] = authenticated_email
    return {"configurable": configurable}


def interrupt_value(result):
    interrupts = result.get("__interrupt__", ())
    assert interrupts
    return interrupts[0].value


def issue(number, state="open"):
    return {
        "number": number,
        "title": f"Support issue {number}",
        "url": f"https://github.com/example/support/issues/{number}",
        "state": state,
        "created_at": "2025-01-01T10:00:00Z",
        "updated_at": "2025-01-02T10:00:00Z",
    }


def build_workflow(tmp_path, ticket_agent, *, checkpointer=None):
    ledger = TicketRequestLedger(tmp_path / "ticket-status-ledger.sqlite3")
    workflow = build_smartdesk_workflow(
        it_agent=Mock(),
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=checkpointer or MemorySaver(),
        ticket_ledger=ledger,
    )
    return workflow, ledger


def add_created_ticket(ledger, number, email=_EMAIL):
    request_id = f"status-request-{number}"
    thread_id = f"creation-thread-{number}"
    ledger.ensure_request(request_id, thread_id)
    assert ledger.claim_creation(request_id, thread_id)["claimed"]
    ledger.mark_created(
        request_id,
        thread_id,
        number,
        f"https://github.com/example/support/issues/{number}",
        f"Support issue {number}",
        email,
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is the status of my ticket?",
        "Can you check my support request?",
        "Is my ticket resolved?",
        "Show my open tickets.",
        "Show my resolved tickets.",
        "I want an update on my issue.",
        "What happened to my previous request?",
    ],
)
def test_router_identifies_ticket_status_requests(question):
    assert route_intent(question) == "ticket_status"


def test_router_keeps_ticket_creation_distinct_from_status():
    assert route_intent("Open a support ticket for my VPN issue.") == "ticket"


def test_missing_email_is_requested_and_resumed(tmp_path):
    ticket_agent = Mock()
    workflow, _ = build_workflow(tmp_path, ticket_agent)
    config = graph_config("status-missing-email")

    paused = workflow.invoke(
        {"question": _QUESTION},
        config=config,
    )

    prompt = interrupt_value(paused)
    assert prompt["kind"] == "ticket_status_email"
    assert "employee email" in prompt["message"]
    ticket_agent.get_ticket_status.assert_not_called()

    result = workflow.invoke(
        Command(resume={"employee_email": _EMAIL}),
        config=config,
    )

    assert result["ticket_status_status"] == "completed"
    assert "could not find any tickets" in result["answer"].casefold()


def test_invalid_email_is_reprompted_before_lookup(tmp_path):
    ticket_agent = Mock()
    workflow, _ = build_workflow(tmp_path, ticket_agent)
    config = graph_config("status-invalid-email")

    workflow.invoke(
        {"question": _QUESTION},
        config=config,
    )
    invalid = workflow.invoke(
        Command(resume={"employee_email": "not-an-email"}),
        config=config,
    )

    prompt = interrupt_value(invalid)
    assert prompt["kind"] == "ticket_status_email"
    assert "valid employee email" in prompt["validation_error"]
    ticket_agent.get_ticket_status.assert_not_called()

    result = workflow.invoke(
        Command(resume={"employee_email": _EMAIL}),
        config=config,
    )
    assert result["ticket_status_status"] == "completed"
    ticket_agent.get_ticket_status.assert_not_called()


def test_email_must_match_trusted_caller_identity(tmp_path):
    ticket_agent = Mock()
    workflow, _ = build_workflow(tmp_path, ticket_agent)

    result = workflow.invoke(
        {
            "question": _QUESTION,
            "employee_email": "other@example.com",
        },
        config=graph_config("status-identity-mismatch"),
    )

    assert result["ticket_status_status"] == "unauthorized"
    assert "could not verify your identity" in result["answer"].casefold()
    ticket_agent.get_ticket_status.assert_not_called()


def test_missing_trusted_identity_fails_closed(tmp_path):
    ticket_agent = Mock()
    workflow, _ = build_workflow(tmp_path, ticket_agent)

    result = workflow.invoke(
        {"question": _QUESTION, "employee_email": _EMAIL},
        config=graph_config("status-no-identity", authenticated_email=None),
    )

    assert result["ticket_status_status"] == "unauthorized"
    assert "could not verify your identity" in result["answer"].casefold()
    ticket_agent.get_ticket_status.assert_not_called()


def test_no_associated_tickets_returns_clear_result(tmp_path):
    ticket_agent = Mock()
    workflow, _ = build_workflow(tmp_path, ticket_agent)

    result = workflow.invoke(
        {
            "question": _QUESTION,
            "employee_email": _EMAIL,
        },
        config=graph_config("status-none"),
    )

    assert result["ticket_status_status"] == "completed"
    assert "could not find any tickets" in result["answer"].casefold()
    ticket_agent.get_ticket_status.assert_not_called()


@pytest.mark.parametrize(
    ("issue_state", "expected_status"),
    [("open", "Open"), ("closed", "Closed")],
)
def test_single_ticket_returns_status_link_and_dates(
    tmp_path,
    issue_state,
    expected_status,
):
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.return_value = issue(42, issue_state)
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 42)

    result = workflow.invoke(
        {
            "question": _QUESTION,
            "employee_email": _EMAIL,
        },
        config=graph_config(f"status-single-{issue_state}"),
    )

    assert result["ticket_status_status"] == "completed"
    assert "Ticket #42" in result["answer"]
    assert f"Status: {expected_status}" in result["answer"]
    assert "https://github.com/example/support/issues/42" in result["answer"]
    assert "Created: 2025-01-01T10:00:00Z" in result["answer"]
    ticket_agent.get_ticket_status.assert_called_once_with(42)


def test_multiple_tickets_allow_selection_and_return_selected_details(tmp_path):
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.side_effect = lambda number: issue(number)
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 41)
    add_created_ticket(ledger, 42)
    config = graph_config("status-multiple")

    paused = workflow.invoke(
        {
            "question": "Show my open tickets.",
            "employee_email": _EMAIL,
        },
        config=config,
    )

    prompt = interrupt_value(paused)
    assert prompt["kind"] == "ticket_status_selection"
    assert {ticket["number"] for ticket in prompt["tickets"]} == {41, 42}
    assert {ticket["choice"] for ticket in prompt["tickets"]} == {1, 2}

    result = workflow.invoke(Command(resume=2), config=config)

    assert result["ticket_status_status"] == "completed"
    assert "Ticket #42" in result["answer"]
    assert "issues/42" in result["answer"]


def test_invalid_ticket_selection_is_reprompted(tmp_path):
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.side_effect = lambda number: issue(number)
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 41)
    add_created_ticket(ledger, 42)
    config = graph_config("status-invalid-selection")

    workflow.invoke(
        {
            "question": _QUESTION,
            "employee_email": _EMAIL,
        },
        config=config,
    )
    invalid = workflow.invoke(Command(resume=5), config=config)

    prompt = interrupt_value(invalid)
    assert prompt["kind"] == "ticket_status_selection"
    assert "Choose a number from 1 to 2" in prompt["validation_error"]

    result = workflow.invoke(Command(resume=1), config=config)
    assert result["ticket_status_status"] == "completed"
    assert "Ticket #41" in result["answer"]


def test_open_ticket_query_filters_closed_tickets(tmp_path):
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.side_effect = lambda number: issue(
        number,
        "open" if number == 41 else "closed",
    )
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 41)
    add_created_ticket(ledger, 42)

    result = workflow.invoke(
        {
            "question": "Show my open tickets.",
            "employee_email": _EMAIL,
        },
        config=graph_config("status-open-filter"),
    )

    assert result["ticket_status_status"] == "completed"
    assert "Ticket #41" in result["answer"]
    assert "Ticket #42" not in result["answer"]


@pytest.mark.parametrize(
    "failure",
    [
        GitHubAPIError("private API detail"),
        GitHubRequestTimeoutError("private timeout detail"),
    ],
    ids=["api-failure", "timeout"],
)
def test_github_failure_returns_safe_status_error(tmp_path, failure, caplog):
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.side_effect = failure
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 42)

    with caplog.at_level(logging.ERROR):
        result = workflow.invoke(
            {
                "question": _QUESTION,
                "employee_email": _EMAIL,
            },
            config=graph_config("status-github-failure"),
        )

    assert result["ticket_status_status"] == "failed"
    assert "could not retrieve ticket status" in result["answer"].casefold()
    assert "private" not in result["answer"]
    assert "private" not in caplog.text


def test_status_lookup_observability_does_not_log_email_or_ticket_body(
    tmp_path,
    caplog,
):
    observability = get_observability()
    observability.clear()
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.return_value = issue(42)
    workflow, ledger = build_workflow(tmp_path, ticket_agent)
    add_created_ticket(ledger, 42)

    with caplog.at_level(logging.INFO, logger="smartdesk.observability"):
        workflow.invoke(
            {
                "question": _QUESTION,
                "employee_email": _EMAIL,
            },
            config=graph_config("status-observability"),
        )

    assert _EMAIL not in caplog.text
    trace = observability.get_traces("status-observability")[0]
    assert trace["status"] == "success"
    assert any(span["name"] == "ticket.status_lookup" for span in trace["spans"])


def test_status_lookup_records_agent_and_github_tool_spans(tmp_path):
    observability = get_observability()
    observability.clear()
    github_service = Mock()
    github_service.get_issue.return_value = issue(42)
    workflow, ledger = build_workflow(
        tmp_path,
        TicketCreationAgent(github_service),
    )
    add_created_ticket(ledger, 42)

    workflow.invoke(
        {
            "question": _QUESTION,
            "employee_email": _EMAIL,
        },
        config=graph_config("status-tool-trace"),
    )

    trace = observability.get_traces("status-tool-trace")[0]
    span_names = {span["name"] for span in trace["spans"]}
    assert "agent.get_ticket_status" in span_names
    assert "github.get_issue_status" in span_names
    assert observability.get_metrics()["tool_calls_total"] == 1


def test_status_email_prompt_resumes_after_workflow_restart(tmp_path):
    checkpoint_path = tmp_path / "status-checkpoints.sqlite3"
    ledger_path = tmp_path / "status-ledger.sqlite3"
    ticket_agent = Mock()
    ticket_agent.get_ticket_status.return_value = issue(42)
    ledger = TicketRequestLedger(ledger_path)
    add_created_ticket(ledger, 42)

    first_saver = create_sqlite_checkpointer(checkpoint_path)
    first_workflow = build_smartdesk_workflow(
        it_agent=Mock(),
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=first_saver,
        ticket_ledger=ledger,
    )
    config = graph_config("status-restart")
    paused = first_workflow.invoke(
        {"question": _QUESTION},
        config=config,
    )
    assert interrupt_value(paused)["kind"] == "ticket_status_email"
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
            Command(resume={"employee_email": _EMAIL}),
            config=config,
        )
    finally:
        second_saver.close()

    assert result["ticket_status_status"] == "completed"
    assert "Ticket #42" in result["answer"]
    ticket_agent.get_ticket_status.assert_called_once_with(42)
