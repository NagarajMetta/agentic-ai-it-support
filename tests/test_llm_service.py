"""Unit tests for the LLM service; all SDK calls are mocked."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai import APIConnectionError, APIError, AuthenticationError

from app.services.llm_service import (
    LLMAPIError,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMService,
    build_grounded_response_format,
)


def test_grounded_response_format_uses_exact_dynamic_citation_ids():
    result = build_grounded_response_format([
        "chunk-001",
        "chunk-002",
        "chunk-001",
    ])

    assert result["type"] == "json_schema"
    json_schema = result["json_schema"]["schema"]
    assert set(json_schema["required"]) == {
        "answer",
        "evidence_status",
        "cited_source_ids",
        "is_abstention",
        "reason",
    }
    assert json_schema["additionalProperties"] is False
    citation_schema = json_schema["properties"]["cited_source_ids"]
    assert citation_schema["type"] == "array"
    assert citation_schema["uniqueItems"] is True
    assert citation_schema["items"]["enum"] == ["chunk-001", "chunk-002"]


def test_grounded_response_format_excludes_unrelated_ids():
    result = build_grounded_response_format(["retrieved-a", "retrieved-b"])
    citation_schema = (
        result["json_schema"]["schema"]["properties"]["cited_source_ids"]
    )

    assert "unknown-id" not in citation_schema["items"]["enum"]
    assert citation_schema["items"]["enum"] == [
        "retrieved-a",
        "retrieved-b",
    ]


def test_grounded_response_format_empty_evidence_uses_safe_json_mode():
    assert build_grounded_response_format([]) == {"type": "json_object"}


def create_env_file(
    tmp_path: Path,
    *,
    api_key: str = "test-api-key",
    model: str = "gpt-test-model",
    base_url: str = "",
) -> Path:
    """Create an isolated dotenv file for a test."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"OPENAI_API_KEY={api_key}\n"
        f"OPENAI_MODEL={model}\n"
        f"OPENAI_BASE_URL={base_url}\n",
        encoding="utf-8",
    )
    return env_file


def make_response(content: str | None) -> SimpleNamespace:
    """Build the small SDK response shape used by the service."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ]
    )


def clear_openai_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure environment values do not override the test dotenv file."""
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_loads_configuration_and_supports_optional_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_openai_environment(monkeypatch)
    env_file = create_env_file(tmp_path, base_url="https://llm.example.test/v1")
    client = MagicMock()

    with patch("app.services.llm_service.OpenAI", return_value=client) as openai:
        service = LLMService(env_file=env_file)

    assert isinstance(service, LLMService)
    openai.assert_called_once_with(
        api_key="test-api-key",
        base_url="https://llm.example.test/v1",
    )


def test_uses_default_base_url_when_not_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_openai_environment(monkeypatch)
    env_file = create_env_file(tmp_path)

    with patch("app.services.llm_service.OpenAI") as openai:
        LLMService(env_file=env_file)

    openai.assert_called_once_with(
        api_key="test-api-key",
        base_url="https://api.openai.com/v1",
    )


def test_missing_api_key_raises_safe_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_openai_environment(monkeypatch)
    env_file = create_env_file(tmp_path, api_key="")

    with (
        patch("app.services.llm_service.OpenAI") as openai,
        pytest.raises(LLMConfigurationError) as error,
    ):
        LLMService(env_file=env_file)

    openai.assert_not_called()
    assert "test-api-key" not in str(error.value)
    assert "OPENAI_API_KEY" in str(error.value)


def test_generate_response_uses_client_once_and_returns_trimmed_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_openai_environment(monkeypatch)
    client = MagicMock()
    client.chat.completions.create.return_value = make_response("  Helpful answer  ")
    env_file = create_env_file(tmp_path, model="gpt-test-model")

    with patch("app.services.llm_service.OpenAI", return_value=client) as openai:
        service = LLMService(env_file=env_file)
        first = service.generate_response("First question")
        second = service.generate_response("Follow-up question")

    assert first == "Helpful answer"
    assert second == "Helpful answer"
    openai.assert_called_once_with(
        api_key="test-api-key",
        base_url="https://api.openai.com/v1",
    )
    assert client.chat.completions.create.call_count == 2
    client.chat.completions.create.assert_any_call(
        model="gpt-test-model",
        messages=[{"role": "user", "content": "First question"}],
        response_format={"type": "json_object"},
    )
    client.chat.completions.create.assert_any_call(
        model="gpt-test-model",
        messages=[{"role": "user", "content": "Follow-up question"}],
        response_format={"type": "json_object"},
    )


def test_strict_json_schema_retries_as_json_object_when_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    clear_openai_environment(monkeypatch)
    client = MagicMock()
    strict_format = build_grounded_response_format(["chunk-001"])
    client.chat.completions.create.side_effect = [
        APIError(
            "strict json_schema is unsupported",
            request=MagicMock(),
            body=None,
        ),
        make_response('{"answer":"Use reset.","cited_source_ids":["chunk-001"]}'),
    ]

    with patch("app.services.llm_service.OpenAI", return_value=client):
        service = LLMService(env_file=create_env_file(tmp_path))
        result = service.generate_response(
            "A question",
            response_format=strict_format,
        )

    assert "Use reset." in result
    assert client.chat.completions.create.call_count == 2
    assert client.chat.completions.create.call_args_list[0].kwargs[
        "response_format"
    ]["type"] == "json_schema"
    assert client.chat.completions.create.call_args_list[1].kwargs[
        "response_format"
    ] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("sdk_error", "service_error", "safe_message"),
    [
        (
            AuthenticationError(
                "provider error containing test-api-key",
                response=MagicMock(),
                body=None,
            ),
            LLMAuthenticationError,
            "authentication failed",
        ),
        (
            APIConnectionError(
                request=MagicMock(),
                message="connection error containing test-api-key",
            ),
            LLMConnectionError,
            "Could not connect",
        ),
        (
            APIError(
                "provider error containing test-api-key",
                request=MagicMock(),
                body=None,
            ),
            LLMAPIError,
            "request failed",
        ),
    ],
)
def test_provider_errors_are_mapped_without_exposing_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sdk_error: Exception,
    service_error: type[Exception],
    safe_message: str,
) -> None:
    clear_openai_environment(monkeypatch)
    client = MagicMock()
    client.chat.completions.create.side_effect = sdk_error

    with patch("app.services.llm_service.OpenAI", return_value=client):
        service = LLMService(env_file=create_env_file(tmp_path))

    with pytest.raises(service_error) as error:
        service.generate_response("A question")

    assert safe_message.lower() in str(error.value).lower()
    assert "test-api-key" not in str(error.value)
    assert "test-api-key" not in caplog.text


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_response_raises_api_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
) -> None:
    clear_openai_environment(monkeypatch)
    client = MagicMock()
    client.chat.completions.create.return_value = make_response(content)

    with patch("app.services.llm_service.OpenAI", return_value=client):
        service = LLMService(env_file=create_env_file(tmp_path))

    with pytest.raises(LLMAPIError, match="empty response"):
        service.generate_response("A question")


def test_response_without_choices_raises_api_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_openai_environment(monkeypatch)
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(choices=[])

    with patch("app.services.llm_service.OpenAI", return_value=client):
        service = LLMService(env_file=create_env_file(tmp_path))

    with pytest.raises(LLMAPIError, match="no response choices"):
        service.generate_response("A question")
