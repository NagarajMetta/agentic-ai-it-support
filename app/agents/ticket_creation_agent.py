"""Prepare support tickets and create them through GitHub Issues."""

import logging
import re
from typing import Literal, TypedDict

from app.services.github_issues_service import (
    CreatedIssue,
    GitHubAPIError,
    GitHubConnectionError,
    GitHubIssuesService,
    GitHubIssuesServiceError,
    GitHubRequestTimeoutError,
)

logger = logging.getLogger(__name__)

_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]+")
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


class TicketValidationError(ValueError):
    """Raised when required ticket details are missing or invalid."""


class TicketCreationAgent:
    """Deterministically prepare support tickets and explicitly create them."""

    def __init__(
        self,
        github_issues_service: GitHubIssuesService | None = None,
    ) -> None:
        self.github_issues_service = github_issues_service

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
            }

        return {
            "status": "created",
            "success": True,
            "issue": issue,
            "error": None,
        }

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
