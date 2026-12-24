"""Prepare support tickets and create them through GitHub Issues."""

import logging
import re
from typing import Literal, NotRequired, TypedDict

from app.observability import get_observability, traced_span
from app.services.github_issues_service import (
    CreatedIssue,
    GitHubAPIError,
    GitHubConnectionError,
    GitHubAuthenticationError,
    GitHubConfigurationError,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubRepositoryNotFoundError,
    GitHubIssuesService,
    GitHubIssuesServiceError,
    GitHubRequestTimeoutError,
    GitHubUnexpectedResponseError,
    GitHubValidationError,
    IssueStatus,
)

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]+")
_ERROR_MESSAGE_MAX_LENGTH = 512
_EMAIL_PATTERN = re.compile(r"(?i)\b[^@\s]+@[^@\s]+\.[^@\s]+\b")
_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\b(?:authorization|proxy-authorization)\s*[:=]\s*"
        r"(?:bearer\s*)?[^\s,;]+"
    ),
    re.compile(
        r"(?i)\b(?:token|password|secret|api[_-]?key)\s*[:=]\s*"
        r"[^\s,;]+"
    ),
    re.compile(
        r"(?i)\b(?:gh[pousr]_[a-z0-9_]+|github_pat_[a-z0-9_]+)\b"
    ),
    re.compile(
        r"(?i)\b(?:secret|password|api[_-]?key|token)"
        r"(?:[-_][a-z0-9_-]+)*\b"
    ),
)
_CREATION_ERROR = (
    "The support ticket could not be created because of a GitHub service error."
)


class PreparedTicket(TypedDict):
    title: str
    body: str
    employee_email: str
    category: str | None
    priority: str | None


class TicketCreationResult(TypedDict):
    status: Literal["created", "failed", "uncertain", "not_confirmed"]
    success: bool
    issue: CreatedIssue | None
    error: str | None
    failure_category: NotRequired[str]
    http_status: NotRequired[int]
    exception_class: NotRequired[str]
    error_message: NotRequired[str]


class TicketValidationError(ValueError):
    """Raised when required ticket details are missing or invalid."""


class TicketCreationAgent:
    """Deterministically prepare support tickets and explicitly create them."""

    def __init__(
        self,
        github_issues_service: GitHubIssuesService | None = None,
    ) -> None:
        self.github_issues_service = github_issues_service

    @staticmethod
    def _safe_failure_diagnostics(
        error: GitHubIssuesServiceError,
    ) -> dict[str, object]:
        if isinstance(error, GitHubConfigurationError):
            category = "configuration"
        elif isinstance(error, GitHubAuthenticationError):
            category = "authentication"
        elif isinstance(error, GitHubPermissionError):
            category = "permission"
        elif isinstance(error, GitHubRepositoryNotFoundError):
            category = "repository"
        elif isinstance(error, GitHubRateLimitError):
            category = "rate_limit"
        elif isinstance(error, GitHubValidationError):
            category = "validation"
        elif isinstance(error, GitHubUnexpectedResponseError):
            category = "response_parsing"
        elif isinstance(error, GitHubConnectionError):
            category = "network"
        elif isinstance(error, GitHubRequestTimeoutError):
            category = "timeout"
        elif isinstance(error, GitHubAPIError):
            category = "http_api"
        else:
            category = "unexpected"

        http_status = getattr(error, "http_status", None)
        diagnostics: dict[str, object] = {
            "failure_category": category,
            "exception_class": type(error).__name__,
        }
        if isinstance(http_status, int) and not isinstance(http_status, bool):
            diagnostics["http_status"] = http_status
        diagnostics["error_message"] = TicketCreationAgent._sanitize_error_message(
            str(error)
        )
        return diagnostics

    @staticmethod
    def _sanitize_error_message(message: str) -> str:
        sanitized = " ".join(
            message.replace("\r", " ").replace("\n", " ").split()
        )
        for pattern in _SECRET_PATTERNS:
            sanitized = pattern.sub("[REDACTED]", sanitized)
        sanitized = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", sanitized)
        if len(sanitized) > _ERROR_MESSAGE_MAX_LENGTH:
            sanitized = (
                sanitized[: _ERROR_MESSAGE_MAX_LENGTH - 3] + "..."
            )
        return sanitized

    @traced_span(
        "agent.prepare_ticket",
        kind="agent",
        agent_name="TicketCreationAgent",
    )
    def prepare_ticket(
        self,
        employee_email: str,
        issue_summary: str,
        issue_description: str,
        category: str | None = None,
        priority: str | None = None,
    ) -> PreparedTicket:
        """Validate details and format a ticket without contacting GitHub."""
        email = self._validate_email(employee_email)
        title = self._validate_required_text(issue_summary, "Issue summary")
        description = self._validate_required_text(
            issue_description, "Issue description"
        )
        normalized_category = self._normalize_optional_text(category, "Category")
        normalized_priority = self._normalize_optional_text(priority, "Priority")

        body_parts = [description]
        if normalized_category:
            body_parts.append(f"Category: {normalized_category}")
        if normalized_priority:
            body_parts.append(f"Priority: {normalized_priority}")

        return {
            "title": title,
            "body": "\n\n".join(body_parts),
            "employee_email": email,
            "category": normalized_category,
            "priority": normalized_priority,
        }

    @traced_span(
        "agent.create_ticket",
        kind="agent",
        agent_name="TicketCreationAgent",
    )
    def create_ticket(
        self,
        ticket: PreparedTicket,
        *,
        confirmed: bool,
        request_id: str | None = None,
    ) -> TicketCreationResult:
        """Create a prepared ticket only after explicit user confirmation."""
        if not confirmed:
            return {
                "status": "not_confirmed",
                "success": False,
                "issue": None,
                "error": "User confirmation is required before creating a ticket.",
            }

        issue_body = ticket["body"]
        if request_id is not None:
            if not isinstance(request_id, str) or not _REQUEST_ID_PATTERN.fullmatch(
                request_id
            ):
                raise TicketValidationError(
                    "A valid ticket request ID is required."
                )
            issue_body = (
                f"{issue_body}\n\n"
                f"<!-- smartdesk-ticket-request:{request_id} -->"
            )

        try:
            github_issues_service = (
                self.github_issues_service
                if self.github_issues_service is not None
                else GitHubIssuesService()
            )
            with get_observability().span(
                "github.create_issue",
                kind="tool",
                agent_name="GitHubIssuesService",
            ):
                issue = github_issues_service.create_issue(
                    title=ticket["title"],
                    body=issue_body,
                    employee_email=ticket["employee_email"],
                )
        except (
            GitHubRequestTimeoutError,
            GitHubConnectionError,
            GitHubAPIError,
        ) as error:
            logger.error(
                "Ticket creation outcome is uncertain (%s).",
                type(error).__name__,
            )
            return {
                "status": "uncertain",
                "success": False,
                "issue": None,
                "error": (
                    "GitHub did not confirm whether it created the issue. "
                    "Check the repository before retrying."
                ),
                **self._safe_failure_diagnostics(error),
            }
        except GitHubIssuesServiceError as error:
            logger.error(
                "Ticket creation failed (%s).",
                type(error).__name__,
            )
            return {
                "status": "failed",
                "success": False,
                "issue": None,
                "error": _CREATION_ERROR,
                **self._safe_failure_diagnostics(error),
            }

        return {
            "status": "created",
            "success": True,
            "issue": issue,
            "error": None,
        }

    @traced_span(
        "agent.reconcile_ticket",
        kind="agent",
        agent_name="TicketCreationAgent",
    )
    def reconcile_ticket(self, request_id: str) -> CreatedIssue | None:
        """Look for a previously created issue without sending a POST."""
        github_issues_service = (
            self.github_issues_service
            if self.github_issues_service is not None
            else GitHubIssuesService()
        )
        with get_observability().span(
            "github.reconcile_issue",
            kind="tool",
            agent_name="GitHubIssuesService",
        ):
            return github_issues_service.find_issue_by_request_id(request_id)

    @traced_span(
        "agent.get_ticket_status",
        kind="agent",
        agent_name="TicketCreationAgent",
    )
    def get_ticket_status(self, issue_number: int) -> IssueStatus:
        """Retrieve an existing ticket's current GitHub issue status."""
        github_issues_service = (
            self.github_issues_service
            if self.github_issues_service is not None
            else GitHubIssuesService()
        )
        with get_observability().span(
            "github.get_issue_status",
            kind="tool",
            agent_name="GitHubIssuesService",
        ):
            return github_issues_service.get_issue(issue_number)

    @staticmethod
    def _validate_required_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise TicketValidationError(
                f"{field_name} is required and cannot be blank."
            )
        return value.strip()

    @staticmethod
    def _validate_email(value: str) -> str:
        if (
            not isinstance(value, str)
            or not _EMAIL_PATTERN.fullmatch(value.strip())
        ):
            raise TicketValidationError(
                "A valid employee email address is required."
            )
        return value.strip()

    @staticmethod
    def _normalize_optional_text(
        value: str | None, field_name: str
    ) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TicketValidationError(
                f"{field_name} must be text when provided."
            )
        return value.strip() or None
