"""Create support issues through the GitHub REST API."""

import os
import re
from pathlib import Path
from typing import Literal, TypedDict

import requests
from dotenv import load_dotenv

_DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
_GITHUB_API_URL = "https://api.github.com"
_GITHUB_API_VERSION = "2022-11-28"
_REQUEST_TIMEOUT_SECONDS = 10
_REPOSITORY_PATTERN = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*"
)
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]+")
_RECONCILIATION_MAX_PAGES = 10


class CreatedIssue(TypedDict):
    number: int
    url: str
    title: str


class IssueStatus(TypedDict):
    number: int
    url: str
    title: str
    state: Literal["open", "closed"]
    created_at: str | None
    updated_at: str | None


class GitHubIssuesServiceError(Exception):
    """Base class for safe GitHub Issues service failures."""


class GitHubConfigurationError(GitHubIssuesServiceError):
    """Raised when GitHub credentials or repository settings are missing."""


class GitHubValidationError(GitHubIssuesServiceError):
    """Raised when issue input is invalid or GitHub rejects its fields."""


class GitHubAuthenticationError(GitHubIssuesServiceError):
    """Raised when GitHub rejects the configured token."""


class GitHubPermissionError(GitHubIssuesServiceError):
    """Raised when the token cannot create issues in the repository."""


class GitHubRepositoryNotFoundError(GitHubIssuesServiceError):
    """Raised when the configured repository does not exist or is inaccessible."""


class GitHubRateLimitError(GitHubIssuesServiceError):
    """Raised when GitHub rate-limits the request."""


class GitHubConnectionError(GitHubIssuesServiceError):
    """Raised when the GitHub API cannot be reached."""


class GitHubRequestTimeoutError(GitHubIssuesServiceError):
    """Raised when issue creation times out with an uncertain outcome."""


class GitHubAPIError(GitHubIssuesServiceError):
    """Raised when the GitHub API returns an unsuccessful response."""


class GitHubUnexpectedResponseError(GitHubAPIError):
    """Raised when GitHub's response does not match the expected issue shape."""


class GitHubReconciliationError(GitHubIssuesServiceError):
    """Raised when GitHub cannot safely confirm a request marker lookup."""


class GitHubIssuesService:
    """Read and create issues in a configured GitHub repository."""

    def __init__(self, env_file: Path | None = None) -> None:
        load_dotenv(
            dotenv_path=env_file if env_file is not None else _DEFAULT_ENV_FILE
        )

        self._token = os.getenv("GITHUB_TOKEN", "").strip()
        if not self._token:
            raise GitHubConfigurationError(
                "GITHUB_TOKEN is missing. Configure it in the project environment."
            )

        repository = os.getenv("GITHUB_REPOSITORY", "").strip()
        if not repository:
            raise GitHubConfigurationError(
                "GITHUB_REPOSITORY is missing. Set it to owner/repository."
            )
        if not _REPOSITORY_PATTERN.fullmatch(repository):
            raise GitHubConfigurationError(
                "GITHUB_REPOSITORY must use the owner/repository format."
            )

        self._repository = repository

    def create_issue(
        self,
        title: str,
        body: str,
        employee_email: str,
    ) -> CreatedIssue:
        """Create an issue and return its number, URL, and title.

        ``body`` is the issue description. A timeout is reported as an
        uncertain outcome and is never retried automatically.
        """
        title = self._validate_text(title, "title")
        description = self._validate_text(body, "body")
        employee_email = self._validate_email(employee_email)

        if len(title) > 256:
            raise GitHubValidationError("Issue title must be 256 characters or fewer.")

        issue_body = (
            f"Employee email: {employee_email}\n\n"
            f"Issue description:\n{description}"
        )
        request_url = (
            f"{_GITHUB_API_URL}/repos/{self._repository}/issues"
        )
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
        }

        try:
            response = requests.post(
                request_url,
                headers=headers,
                json={"title": title, "body": issue_body},
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.Timeout:
            raise GitHubRequestTimeoutError(
                "GitHub issue creation timed out. The issue may have been "
                "created; check the repository before retrying."
            ) from None
        except requests.exceptions.ConnectionError:
            raise GitHubConnectionError(
                "Could not connect to the GitHub API."
            ) from None
        except requests.exceptions.RequestException:
            raise GitHubAPIError(
                "The GitHub issue request could not be completed."
            ) from None

        self._raise_for_error_response(response)
        if response.status_code != 201:
            error = GitHubUnexpectedResponseError(
                "GitHub returned an unexpected response while creating the issue."
            )
            error.http_status = response.status_code
            raise error

        try:
            payload = response.json()
        except ValueError:
            error = GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            )
            error.http_status = response.status_code
            raise error from None

        if not isinstance(payload, dict):
            error = GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            )
            error.http_status = response.status_code
            raise error

        number = payload.get("number")
        issue_url = payload.get("html_url")
        issue_title = payload.get("title")
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or number <= 0
            or not isinstance(issue_url, str)
            or not issue_url.strip()
            or not isinstance(issue_title, str)
            or not issue_title.strip()
        ):
            error = GitHubUnexpectedResponseError(
                "GitHub returned an incomplete issue response."
            )
            error.http_status = response.status_code
            raise error

        return {
            "number": number,
            "url": issue_url,
            "title": issue_title,
        }

    def get_issue(self, issue_number: int) -> IssueStatus:
        """Retrieve the current status of a known issue by its number."""
        if (
            isinstance(issue_number, bool)
            or not isinstance(issue_number, int)
            or issue_number <= 0
        ):
            raise GitHubValidationError("A valid issue number is required.")

        request_url = (
            f"{_GITHUB_API_URL}/repos/{self._repository}/issues/{issue_number}"
        )
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
        }
        try:
            response = requests.get(
                request_url,
                headers=headers,
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.Timeout:
            raise GitHubRequestTimeoutError(
                "GitHub ticket status lookup timed out."
            ) from None
        except requests.exceptions.ConnectionError:
            raise GitHubConnectionError(
                "Could not connect to the GitHub API."
            ) from None
        except requests.exceptions.RequestException:
            raise GitHubAPIError(
                "The GitHub ticket status lookup could not be completed."
            ) from None

        if response.status_code == 401:
            raise GitHubAuthenticationError(
                "GitHub rejected the configured token."
            )
        if response.status_code == 403:
            if self._is_rate_limited(response):
                raise GitHubRateLimitError(
                    "GitHub rate-limited the request. Try again later."
                )
            raise GitHubPermissionError(
                "The configured token cannot read issues in this repository."
            )
        if response.status_code == 404:
            raise GitHubRepositoryNotFoundError(
                "The GitHub issue was not found or is inaccessible."
            )
        if response.status_code == 429:
            raise GitHubRateLimitError(
                "GitHub rate-limited the request. Try again later."
            )
        if response.status_code != 200:
            raise GitHubAPIError(
                "GitHub could not retrieve the ticket status."
            )

        try:
            payload = response.json()
        except ValueError:
            raise GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            ) from None

        if not isinstance(payload, dict) or "pull_request" in payload:
            raise GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            )
        number = payload.get("number")
        title = payload.get("title")
        issue_url = payload.get("html_url")
        state = payload.get("state")
        created_at = payload.get("created_at")
        updated_at = payload.get("updated_at")
        if (
            isinstance(number, bool)
            or number != issue_number
            or not isinstance(title, str)
            or not title.strip()
            or not isinstance(issue_url, str)
            or not issue_url.strip()
            or not isinstance(state, str)
            or state not in {"open", "closed"}
            or (
                created_at is not None
                and (not isinstance(created_at, str) or not created_at.strip())
            )
            or (
                updated_at is not None
                and (not isinstance(updated_at, str) or not updated_at.strip())
            )
        ):
            raise GitHubUnexpectedResponseError(
                "GitHub returned an incomplete issue response."
            )

        return {
            "number": number,
            "url": issue_url,
            "title": title,
            "state": state,
            "created_at": created_at,
            "updated_at": updated_at,
        }

    def find_issue_by_request_id(
        self,
        request_id: str,
    ) -> CreatedIssue | None:
        """Find an issue carrying the exact SmartDesk request marker.

        A missing marker is not proof that a previous POST failed, so callers
        must not use a ``None`` result to retry issue creation automatically.
        """
        if (
            not isinstance(request_id, str)
            or not _REQUEST_ID_PATTERN.fullmatch(request_id)
        ):
            raise GitHubValidationError("A valid ticket request ID is required.")

        marker = f"<!-- smartdesk-ticket-request:{request_id} -->"
        request_url = f"{_GITHUB_API_URL}/repos/{self._repository}/issues"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
        }
        matches: list[CreatedIssue] = []

        for page in range(1, _RECONCILIATION_MAX_PAGES + 1):
            try:
                response = requests.get(
                    request_url,
                    headers=headers,
                    params={
                        "state": "all",
                        "per_page": 100,
                        "page": page,
                    },
                    timeout=_REQUEST_TIMEOUT_SECONDS,
                )
            except requests.exceptions.RequestException:
                raise GitHubReconciliationError(
                    "GitHub could not complete the ticket reconciliation lookup."
                ) from None

            if response.status_code != 200:
                self._raise_for_error_response(response)
                raise GitHubReconciliationError(
                    "GitHub returned an unexpected reconciliation response."
                )

            try:
                issues = response.json()
            except ValueError:
                raise GitHubReconciliationError(
                    "GitHub returned an invalid reconciliation response."
                ) from None
            if not isinstance(issues, list):
                raise GitHubReconciliationError(
                    "GitHub returned an invalid reconciliation response."
                )

            for issue in issues:
                if (
                    not isinstance(issue, dict)
                    or "pull_request" in issue
                    or not isinstance(issue.get("body"), str)
                    or marker not in issue["body"]
                ):
                    continue

                number = issue.get("number")
                issue_url = issue.get("html_url")
                title = issue.get("title")
                if (
                    isinstance(number, bool)
                    or not isinstance(number, int)
                    or number <= 0
                    or not isinstance(issue_url, str)
                    or not issue_url.strip()
                    or not isinstance(title, str)
                    or not title.strip()
                ):
                    raise GitHubReconciliationError(
                        "GitHub returned an incomplete matching issue."
                    )
                matches.append({
                    "number": number,
                    "url": issue_url,
                    "title": title,
                })

            has_next_page = 'rel="next"' in response.headers.get("Link", "")
            if not has_next_page:
                break
            if page == _RECONCILIATION_MAX_PAGES:
                raise GitHubReconciliationError(
                    "GitHub reconciliation exceeded the safe page limit."
                )

        if len(matches) > 1:
            raise GitHubReconciliationError(
                "Multiple GitHub issues contain the same ticket request marker."
            )
        return matches[0] if matches else None

    @staticmethod
    def _validate_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise GitHubValidationError(
                f"Issue {field_name} must be a non-empty string."
            )
        return value.strip()

    @staticmethod
    def _validate_email(value: str) -> str:
        if (
            not isinstance(value, str)
            or not _EMAIL_PATTERN.fullmatch(value.strip())
        ):
            raise GitHubValidationError(
                "Employee email must be a valid email address."
            )
        return value.strip()

    @staticmethod
    def _raise_for_error_response(response: requests.Response) -> None:
        status_code = response.status_code
        if status_code == 401:
            error = GitHubAuthenticationError(
                "GitHub rejected the configured token."
            )
            error.http_status = status_code
            raise error
        if status_code == 403:
            if GitHubIssuesService._is_rate_limited(response):
                error = GitHubRateLimitError(
                    "GitHub rate-limited the request. Try again later."
                )
                error.http_status = status_code
                raise error
            error = GitHubPermissionError(
                "The configured token does not have permission to create "
                "issues in this repository."
            )
            error.http_status = status_code
            raise error
        if status_code == 429:
            error = GitHubRateLimitError(
                "GitHub rate-limited the request. Try again later."
            )
            error.http_status = status_code
            raise error
        if status_code == 404:
            error = GitHubRepositoryNotFoundError(
                "The configured repository was not found or is inaccessible."
            )
            error.http_status = status_code
            raise error
        if status_code == 422:
            error = GitHubValidationError(
                "GitHub rejected the issue fields."
            )
            error.http_status = status_code
            raise error
        if status_code != 201 and status_code not in {200}:
            error = GitHubAPIError(
                f"GitHub issue creation failed with HTTP status {status_code}."
            )
            error.http_status = status_code
            raise error

    @staticmethod
    def _is_rate_limited(response: requests.Response) -> bool:
        if (
            response.headers.get("X-RateLimit-Remaining") == "0"
            or response.headers.get("Retry-After") is not None
        ):
            return True

        try:
            payload = response.json()
        except ValueError:
            return False

        message = payload.get("message", "") if isinstance(payload, dict) else ""
        return isinstance(message, str) and "rate limit" in message.casefold()
