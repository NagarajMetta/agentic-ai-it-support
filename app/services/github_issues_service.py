"""Create support issues through the GitHub REST API."""

import os
import re
from pathlib import Path
from typing import TypedDict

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


class CreatedIssue(TypedDict):
    number: int
    url: str
    title: str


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


class GitHubIssuesService:
    """Create issues in a configured GitHub repository."""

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
            raise GitHubUnexpectedResponseError(
                "GitHub returned an unexpected response while creating the issue."
            )

        try:
            payload = response.json()
        except ValueError:
            raise GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            ) from None

        if not isinstance(payload, dict):
            raise GitHubUnexpectedResponseError(
                "GitHub returned an invalid issue response."
            )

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
            raise GitHubUnexpectedResponseError(
                "GitHub returned an incomplete issue response."
            )

        return {
            "number": number,
            "url": issue_url,
            "title": issue_title,
        }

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
            raise GitHubAuthenticationError(
                "GitHub rejected the configured token."
            )
        if status_code == 403:
            if GitHubIssuesService._is_rate_limited(response):
                raise GitHubRateLimitError(
                    "GitHub rate-limited the request. Try again later."
                )
            raise GitHubPermissionError(
                "The configured token does not have permission to create "
                "issues in this repository."
            )
        if status_code == 429:
            raise GitHubRateLimitError(
                "GitHub rate-limited the request. Try again later."
            )
        if status_code == 404:
            raise GitHubRepositoryNotFoundError(
                "The configured repository was not found or is inaccessible."
            )
        if status_code == 422:
            raise GitHubValidationError(
                "GitHub rejected the issue fields."
            )
        if status_code != 201 and status_code not in {200}:
            raise GitHubAPIError(
                f"GitHub issue creation failed with HTTP status {status_code}."
            )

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
