from unittest.mock import Mock, patch

import pytest
import requests

from app.services.github_issues_service import (
    GitHubAPIError,
    GitHubAuthenticationError,
    GitHubConfigurationError,
    GitHubConnectionError,
    GitHubIssuesService,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubReconciliationError,
    GitHubRepositoryNotFoundError,
    GitHubRequestTimeoutError,
    GitHubUnexpectedResponseError,
    GitHubValidationError,
)

_TOKEN = "test-github-token"
_REPOSITORY = "smartdesk/support"


def create_service(monkeypatch, *, token=_TOKEN, repository=_REPOSITORY):
    monkeypatch.setattr(
        "app.services.github_issues_service.load_dotenv",
        lambda **kwargs: None,
    )
    if token is None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    else:
        monkeypatch.setenv("GITHUB_TOKEN", token)
    if repository is None:
        monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    else:
        monkeypatch.setenv("GITHUB_REPOSITORY", repository)
    return GitHubIssuesService()


def make_response(status_code, payload=None, headers=None):
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.json.return_value = payload
    return response


def test_successful_issue_creation_returns_structured_result(monkeypatch):
    service = create_service(monkeypatch)
    response = make_response(
        201,
        {
            "number": 42,
            "html_url": "https://github.com/smartdesk/support/issues/42",
            "title": "VPN connection failure",
        },
    )

    with patch(
        "app.services.github_issues_service.requests.post",
        return_value=response,
    ) as post:
        result = service.create_issue(
            title="VPN connection failure",
            body="The VPN disconnects during sign-in.",
            employee_email="employee@example.com",
        )

    assert result == {
        "number": 42,
        "url": "https://github.com/smartdesk/support/issues/42",
        "title": "VPN connection failure",
    }
    post.assert_called_once_with(
        "https://api.github.com/repos/smartdesk/support/issues",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {_TOKEN}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "title": "VPN connection failure",
            "body": (
                "Employee email: employee@example.com\n\n"
                "Issue description:\nThe VPN disconnects during sign-in."
            ),
        },
        timeout=10,
    )


@pytest.mark.parametrize(
    ("token", "repository", "message"),
    [
        (None, _REPOSITORY, "GITHUB_TOKEN"),
        (_TOKEN, None, "GITHUB_REPOSITORY"),
    ],
)
def test_missing_configuration_fails_before_request(
    monkeypatch, token, repository, message
):
    with pytest.raises(GitHubConfigurationError, match=message):
        create_service(monkeypatch, token=token, repository=repository)


@pytest.mark.parametrize(
    "repository",
    ["owner-only", "/repository", "owner/", "owner/repository/extra", "owner/repo name"],
)
def test_invalid_repository_format_fails_before_request(monkeypatch, repository):
    with pytest.raises(GitHubConfigurationError, match="owner/repository"):
        create_service(monkeypatch, repository=repository)


@pytest.mark.parametrize(
    ("status_code", "headers", "payload", "error_type"),
    [
        (401, {}, {"message": "token rejected"}, GitHubAuthenticationError),
        (
            403,
            {},
            {"message": "Resource not accessible by integration"},
            GitHubPermissionError,
        ),
        (404, {}, {"message": "Not Found"}, GitHubRepositoryNotFoundError),
        (422, {}, {"message": "Validation Failed"}, GitHubValidationError),
        (
            403,
            {"X-RateLimit-Remaining": "0"},
            {"message": "API rate limit exceeded"},
            GitHubRateLimitError,
        ),
        (
            429,
            {},
            {"message": "secondary rate limit"},
            GitHubRateLimitError,
        ),
    ],
    ids=[
        "authentication",
        "permission",
        "repository",
        "validation",
        "rate-limit-403",
        "rate-limit-429",
    ],
)
def test_github_errors_are_mapped_without_exposing_token(
    monkeypatch, status_code, headers, payload, error_type
):
    service = create_service(monkeypatch)
    response = make_response(status_code, payload, headers)

    with patch(
        "app.services.github_issues_service.requests.post",
        return_value=response,
    ) as post:
        with pytest.raises(error_type) as error:
            service.create_issue(
                "Support request",
                "Description",
                "employee@example.com",
            )

    assert _TOKEN not in str(error.value)
    assert getattr(error.value, "http_status", None) == status_code
    post.assert_called_once()


@pytest.mark.parametrize(
    ("title", "body", "employee_email"),
    [
        (" ", "Description", "employee@example.com"),
        ("Title", "", "employee@example.com"),
        ("Title", "Description", "not-an-email"),
    ],
)
def test_invalid_issue_fields_fail_before_request(
    monkeypatch, title, body, employee_email
):
    service = create_service(monkeypatch)

    with patch(
        "app.services.github_issues_service.requests.post"
    ) as post, pytest.raises(GitHubValidationError):
        service.create_issue(title, body, employee_email)

    post.assert_not_called()


def test_connection_error_is_mapped_without_exposing_token(monkeypatch):
    service = create_service(monkeypatch)

    with patch(
        "app.services.github_issues_service.requests.post",
        side_effect=requests.exceptions.ConnectionError(_TOKEN),
    ) as post:
        with pytest.raises(GitHubConnectionError) as error:
            service.create_issue(
                "Support request",
                "Description",
                "employee@example.com",
            )

    assert _TOKEN not in str(error.value)
    post.assert_called_once()


def test_request_exception_is_mapped_without_exposing_token(monkeypatch):
    service = create_service(monkeypatch)

    with patch(
        "app.services.github_issues_service.requests.post",
        side_effect=requests.exceptions.RequestException(
            "token=example-secret"
        ),
    ) as post:
        with pytest.raises(GitHubAPIError) as error:
            service.create_issue(
                "Support request",
                "Description",
                "employee@example.com",
            )

    assert "example-secret" not in str(error.value)
    post.assert_called_once()


def test_timeout_is_uncertain_and_not_retried(monkeypatch):
    service = create_service(monkeypatch)

    with patch(
        "app.services.github_issues_service.requests.post",
        side_effect=requests.exceptions.Timeout(_TOKEN),
    ) as post:
        with pytest.raises(GitHubRequestTimeoutError) as error:
            service.create_issue(
                "Support request",
                "Description",
                "employee@example.com",
            )

    assert "may have been created" in str(error.value)
    assert _TOKEN not in str(error.value)
    post.assert_called_once()


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (200, {"number": 42, "html_url": "https://github.com/x/y/issues/42", "title": "Title"}),
        (201, {"number": "42", "html_url": "https://github.com/x/y/issues/42", "title": "Title"}),
        (201, {"number": 42, "html_url": "", "title": "Title"}),
        (201, None),
    ],
    ids=["unexpected-status", "invalid-number", "missing-url", "invalid-json-shape"],
)
def test_unexpected_api_response_does_not_report_success(
    monkeypatch, status_code, payload
):
    service = create_service(monkeypatch)
    response = make_response(status_code, payload)

    with patch(
        "app.services.github_issues_service.requests.post",
        return_value=response,
    ) as post, pytest.raises(GitHubAPIError):
        service.create_issue(
            "Support request",
            "Description",
            "employee@example.com",
        )

    post.assert_called_once()


def test_invalid_json_response_is_reported_as_unexpected(monkeypatch):
    service = create_service(monkeypatch)
    response = make_response(201)
    response.json.side_effect = ValueError("invalid response")

    with patch(
        "app.services.github_issues_service.requests.post",
        return_value=response,
    ), pytest.raises(GitHubUnexpectedResponseError):
        service.create_issue(
            "Support request",
            "Description",
            "employee@example.com",
        )


def test_reconciliation_finds_exact_marker_across_pages(monkeypatch):
    service = create_service(monkeypatch)
    request_id = "request-123"
    first_page = make_response(
        200,
        [
            {
                "number": 10,
                "html_url": "https://github.com/smartdesk/support/pull/10",
                "title": "Pull request",
                "body": f"<!-- smartdesk-ticket-request:{request_id} -->",
                "pull_request": {},
            }
        ],
        {"Link": '<https://api.github.com/page=2>; rel="next"'},
    )
    second_page = make_response(
        200,
        [
            {
                "number": 42,
                "html_url": "https://github.com/smartdesk/support/issues/42",
                "title": "Recovered VPN issue",
                "body": (
                    "Description\n"
                    f"<!-- smartdesk-ticket-request:{request_id} -->"
                ),
            }
        ],
    )

    with patch(
        "app.services.github_issues_service.requests.get",
        side_effect=[first_page, second_page],
    ) as get:
        issue = service.find_issue_by_request_id(request_id)

    assert issue == {
        "number": 42,
        "url": "https://github.com/smartdesk/support/issues/42",
        "title": "Recovered VPN issue",
    }
    assert get.call_count == 2
    assert get.call_args_list[0].kwargs["params"]["page"] == 1
    assert get.call_args_list[1].kwargs["params"]["page"] == 2


def test_reconciliation_missing_marker_returns_none_without_post(monkeypatch):
    service = create_service(monkeypatch)
    response = make_response(
        200,
        [
            {
                "number": 2,
                "html_url": "https://github.com/smartdesk/support/issues/2",
                "title": "Unrelated issue",
                "body": "No SmartDesk marker",
            }
        ],
    )

    with (
        patch(
            "app.services.github_issues_service.requests.get",
            return_value=response,
        ) as get,
        patch("app.services.github_issues_service.requests.post") as post,
    ):
        assert service.find_issue_by_request_id("request-123") is None

    get.assert_called_once()
    post.assert_not_called()


def test_reconciliation_rejects_duplicate_request_markers(monkeypatch):
    service = create_service(monkeypatch)
    marker = "<!-- smartdesk-ticket-request:request-123 -->"
    response = make_response(
        200,
        [
            {
                "number": number,
                "html_url": f"https://github.com/smartdesk/support/issues/{number}",
                "title": f"Issue {number}",
                "body": marker,
            }
            for number in (1, 2)
        ],
    )

    with (
        patch(
            "app.services.github_issues_service.requests.get",
            return_value=response,
        ),
        pytest.raises(GitHubReconciliationError, match="Multiple"),
    ):
        service.find_issue_by_request_id("request-123")


def test_reconciliation_timeout_is_reported_safely(monkeypatch):
    service = create_service(monkeypatch)

    with patch(
        "app.services.github_issues_service.requests.get",
        side_effect=requests.exceptions.Timeout(_TOKEN),
    ) as get, pytest.raises(GitHubReconciliationError) as error:
        service.find_issue_by_request_id("request-123")

    assert _TOKEN not in str(error.value)
    get.assert_called_once()


def test_get_issue_returns_validated_status_and_dates(monkeypatch):
    service = create_service(monkeypatch)
    response = make_response(
        200,
        {
            "number": 42,
            "html_url": "https://github.com/smartdesk/support/issues/42",
            "title": "VPN connection failure",
            "state": "closed",
            "created_at": "2025-01-01T10:00:00Z",
            "updated_at": "2025-01-02T10:00:00Z",
        },
    )

    with patch(
        "app.services.github_issues_service.requests.get",
        return_value=response,
    ) as get:
        issue = service.get_issue(42)

    assert issue == {
        "number": 42,
        "url": "https://github.com/smartdesk/support/issues/42",
        "title": "VPN connection failure",
        "state": "closed",
        "created_at": "2025-01-01T10:00:00Z",
        "updated_at": "2025-01-02T10:00:00Z",
    }
    assert get.call_args.args[0].endswith("/issues/42")
    assert get.call_args.kwargs["timeout"] == 10


@pytest.mark.parametrize(
    ("payload", "status_code", "error_type"),
    [
        ({"number": 42}, 200, GitHubUnexpectedResponseError),
        (
            {
                "number": 42,
                "html_url": "https://github.com/x/y/issues/42",
                "title": "Issue",
                "state": "unknown",
            },
            200,
            GitHubUnexpectedResponseError,
        ),
        ({"message": "Not Found"}, 404, GitHubRepositoryNotFoundError),
    ],
)
def test_get_issue_rejects_invalid_responses(
    monkeypatch,
    payload,
    status_code,
    error_type,
):
    service = create_service(monkeypatch)
    response = make_response(status_code, payload)

    with (
        patch(
            "app.services.github_issues_service.requests.get",
            return_value=response,
        ) as get,
        pytest.raises(error_type),
    ):
        service.get_issue(42)

    get.assert_called_once()


def test_get_issue_timeout_is_safe_and_not_retried(monkeypatch):
    service = create_service(monkeypatch)

    with (
        patch(
            "app.services.github_issues_service.requests.get",
            side_effect=requests.exceptions.Timeout(_TOKEN),
        ) as get,
        pytest.raises(GitHubRequestTimeoutError) as error,
    ):
        service.get_issue(42)

    assert _TOKEN not in str(error.value)
    assert "status lookup timed out" in str(error.value)
    get.assert_called_once()
