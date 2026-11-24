import os
from unittest.mock import Mock, patch

import requests
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.ticket_creation_agent import TicketCreationAgent
from app.services.github_issues_service import GitHubIssuesService
from app.services.ticket_request_ledger import TicketRequestLedger
from app.workflow.smartdesk_workflow import build_smartdesk_workflow

_TICKET_INPUT = {
    "question": "Please create a support ticket.",
    "employee_email": "employee@example.com",
    "issue_summary": "VPN connection failure",
    "issue_description": "The VPN disconnects during sign-in.",
    "category": "Network",
}
_THREAD_ID = "workflow-to-github-integration"


def build_workflow(tmp_path):
    with patch.dict(
        os.environ,
        {
            "GITHUB_TOKEN": "test-token",
            "GITHUB_REPOSITORY": "example/support",
        },
    ):
        service = GitHubIssuesService()
    ticket_agent = TicketCreationAgent(service)
    workflow = build_smartdesk_workflow(
        ticket_agent=ticket_agent,
        checkpointer=MemorySaver(),
        ticket_ledger=TicketRequestLedger(tmp_path / "ticket-ledger.sqlite3"),
    )
    return workflow


def make_github_response():
    response = Mock()
    response.status_code = 201
    response.json.return_value = {
        "number": 42,
        "html_url": "https://github.com/example/support/issues/42",
        "title": "VPN connection failure",
    }
    return response


def pause_at_confirmation(workflow):
    return workflow.invoke(
        _TICKET_INPUT,
        config={"configurable": {"thread_id": _THREAD_ID}},
    )


def test_approval_creates_one_github_issue_after_preview(tmp_path):
    workflow = build_workflow(tmp_path)
    response = make_github_response()

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch("app.services.github_issues_service.requests.post", return_value=response)
        as post,
    ):
        paused = pause_at_confirmation(workflow)
        interrupt_value = paused["__interrupt__"][0].value
        assert interrupt_value["kind"] == "ticket_confirmation"
        assert interrupt_value["preview"]["title"] == "VPN connection failure"
        assert post.call_count == 0

        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 42
    assert post.call_count == 1
    payload = post.call_args.kwargs["json"]
    assert payload["title"] == "VPN connection failure"
    assert "employee@example.com" in payload["body"]
    assert "The VPN disconnects during sign-in." in payload["body"]
    assert "smartdesk-ticket-request:" in payload["body"]


def test_rejection_never_posts_to_github(tmp_path):
    workflow = build_workflow(tmp_path)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch("app.services.github_issues_service.requests.post") as post,
    ):
        pause_at_confirmation(workflow)
        result = workflow.invoke(
            Command(resume="no"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "cancelled"
    post.assert_not_called()


def test_timeout_is_uncertain_and_replay_does_not_post_again(tmp_path):
    workflow = build_workflow(tmp_path)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch(
            "app.services.github_issues_service.requests.post",
            side_effect=requests.exceptions.Timeout,
        ) as post,
    ):
        paused = pause_at_confirmation(workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )
        replay = workflow.invoke(
            {
                "question": _TICKET_INPUT["question"],
                "ticket_request_id": request_id,
            },
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "uncertain"
    assert replay["ticket_creation_status"] == "uncertain"
    post.assert_called_once()
