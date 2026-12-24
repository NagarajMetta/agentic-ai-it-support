import logging
from unittest.mock import Mock

import pytest

from app.agents.ticket_creation_agent import (
    TicketCreationAgent,
    TicketValidationError,
)
from app.services.github_issues_service import (
    GitHubAPIError,
    GitHubAuthenticationError,
    GitHubIssuesServiceError,
    GitHubRequestTimeoutError,
)


@pytest.fixture
def github_service():
    return Mock()


@pytest.fixture
def ticket_agent(github_service):
    return TicketCreationAgent(github_service)


def test_prepares_ticket_with_required_fields(ticket_agent):
    ticket = ticket_agent.prepare_ticket(
        employee_email=" employee@example.com ",
        issue_summary=" Laptop will not start ",
        issue_description="The device does not power on.",
    )

    assert ticket == {
        "title": "Laptop will not start",
        "body": "The device does not power on.",
        "employee_email": "employee@example.com",
        "category": None,
        "priority": None,
    }


@pytest.mark.parametrize(
    ("employee_email", "issue_summary", "issue_description", "message"),
    [
        ("", "Summary", "Description", "employee email"),
        ("not-an-email", "Summary", "Description", "valid employee email"),
        ("employee@example.com", " ", "Description", "Issue summary"),
        ("employee@example.com", "Summary", "\t", "Issue description"),
    ],
)
def test_missing_or_invalid_required_fields_are_rejected(
    ticket_agent,
    employee_email,
    issue_summary,
    issue_description,
    message,
):
    with pytest.raises(TicketValidationError, match=message):
        ticket_agent.prepare_ticket(
            employee_email=employee_email,
            issue_summary=issue_summary,
            issue_description=issue_description,
        )


def test_optional_category_and_priority_are_included_in_ticket_body(ticket_agent):
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="Connection fails on the office network.",
        category="Network",
        priority="High",
    )

    assert ticket["category"] == "Network"
    assert ticket["priority"] == "High"
    assert ticket["body"] == (
        "Connection fails on the office network.\n\n"
        "Category: Network\n\n"
        "Priority: High"
    )


def test_preparation_does_not_call_github(github_service, ticket_agent):
    ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="Laptop will not start",
        issue_description="The device does not power on.",
        category="Hardware",
        priority="Normal",
    )

    github_service.create_issue.assert_not_called()
    github_service.assert_not_called()


def test_explicit_creation_calls_service_and_returns_structured_result(
    github_service, ticket_agent
):
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="Laptop will not start",
        issue_description="The device does not power on.",
        category="Hardware",
        priority="Normal",
    )
    issue = {
        "number": 17,
        "url": "https://github.com/example/support/issues/17",
        "title": "Laptop will not start",
    }
    github_service.create_issue.return_value = issue

    result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result == {
        "status": "created",
        "success": True,
        "issue": issue,
        "error": None,
    }
    github_service.create_issue.assert_called_once_with(
        title="Laptop will not start",
        body=(
            "The device does not power on.\n\n"
            "Category: Hardware\n\n"
            "Priority: Normal"
        ),
        employee_email="employee@example.com",
    )


def test_creation_adds_request_marker_to_issue_description(
    github_service, ticket_agent
):
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="Laptop will not start",
        issue_description="The device does not power on.",
    )
    github_service.create_issue.return_value = {
        "number": 17,
        "url": "https://github.com/example/support/issues/17",
        "title": "Laptop will not start",
    }

    result = ticket_agent.create_ticket(
        ticket,
        confirmed=True,
        request_id="request-123",
    )

    assert result["status"] == "created"
    call = github_service.create_issue.call_args.kwargs
    assert "<!-- smartdesk-ticket-request:request-123 -->" in call["body"]


def test_github_service_error_returns_safe_failure_without_token(
    github_service, ticket_agent, caplog
):
    error = GitHubAuthenticationError(
        "Authorization: Bearer example-secret employee@example.com"
    )
    error.http_status = 401
    github_service.create_issue.side_effect = error
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="The connection fails.",
    )

    with caplog.at_level(logging.ERROR):
        result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result == {
        "status": "failed",
        "success": False,
        "issue": None,
        "error": (
            "The support ticket could not be created because of a "
            "GitHub service error."
        ),
        "failure_category": "authentication",
        "exception_class": "GitHubAuthenticationError",
        "http_status": 401,
        "error_message": (
            "[REDACTED] [REDACTED_EMAIL]"
        ),
    }
    assert "example-secret" not in str(result)
    assert "employee@example.com" not in str(result)
    assert "example-secret" not in caplog.text
    assert "employee@example.com" not in caplog.text


def test_request_exception_diagnostics_are_sanitized_and_bounded(
    github_service, ticket_agent
):
    error = GitHubAPIError(
        "token=example-secret " + ("sensitive " * 100)
    )
    error.http_status = 503
    github_service.create_issue.side_effect = error
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="The connection fails.",
    )

    result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result["failure_category"] == "http_api"
    assert result["exception_class"] == "GitHubAPIError"
    assert result["http_status"] == 503
    assert "example-secret" not in result["error_message"]
    assert len(result["error_message"]) <= 512


def test_base_github_service_error_is_handled(github_service, ticket_agent):
    github_service.create_issue.side_effect = GitHubIssuesServiceError(
        "service failure"
    )
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="The connection fails.",
    )

    result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result["success"] is False
    assert result["status"] == "failed"
    assert result["issue"] is None
    assert result["error"]


def test_github_timeout_is_reported_as_uncertain_without_token(
    github_service, ticket_agent
):
    github_service.create_issue.side_effect = GitHubRequestTimeoutError(
        "timeout with secret-token"
    )
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="The connection fails.",
    )

    result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result["status"] == "uncertain"
    assert result["success"] is False
    assert result["issue"] is None
    assert "check the repository before retrying" in result["error"].casefold()
    assert "secret-token" not in result["error"]
    github_service.create_issue.assert_called_once()


def test_creation_without_confirmation_does_not_call_github(
    github_service, ticket_agent
):
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="VPN is unavailable",
        issue_description="The connection fails.",
    )

    result = ticket_agent.create_ticket(ticket, confirmed=False)

    assert result == {
        "status": "not_confirmed",
        "success": False,
        "issue": None,
        "error": "User confirmation is required before creating a ticket.",
    }
    github_service.create_issue.assert_not_called()


def test_reconciliation_checks_existing_marker_without_creating(
    github_service, ticket_agent
):
    issue = {
        "number": 17,
        "url": "https://github.com/example/support/issues/17",
        "title": "VPN is unavailable",
    }
    github_service.find_issue_by_request_id.return_value = issue

    result = ticket_agent.reconcile_ticket("request-123")

    assert result == issue
    github_service.find_issue_by_request_id.assert_called_once_with("request-123")
    github_service.create_issue.assert_not_called()
