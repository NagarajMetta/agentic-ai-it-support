"""Reusable service for generating responses with the OpenAI Python SDK."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI

logger = logging.getLogger(__name__)

_DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"


class LLMServiceError(Exception):
    """Base exception for safe, user-facing LLM service failures."""


class LLMConfigurationError(LLMServiceError):
    """Raised when the LLM service configuration is incomplete."""


class LLMAuthenticationError(LLMServiceError):
    """Raised when the LLM provider rejects authentication."""


class LLMConnectionError(LLMServiceError):
    """Raised when the LLM provider cannot be reached."""


class LLMAPIError(LLMServiceError):
    """Raised when the LLM API request fails or returns no usable text."""


def build_grounded_response_format(
    citation_ids: list[str],
) -> dict[str, object]:
    """Build provider structured-output format for exact retrieved citation IDs."""
    unique_ids = list(dict.fromkeys(
        citation_id.strip()
        for citation_id in citation_ids
        if isinstance(citation_id, str) and citation_id.strip()
    ))
    if not unique_ids:
        return {"type": "json_object"}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "grounded_response",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "answer",
                    "evidence_status",
                    "cited_source_ids",
                    "is_abstention",
                    "reason",
                ],
                "properties": {
                    "answer": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "evidence_status": {
                        "type": "string",
                        "enum": ["SUFFICIENT"],
                    },
                    "cited_source_ids": {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {
                            "type": "string",
                            "enum": unique_ids,
                        },
                    },
                    "is_abstention": {
                        "type": "boolean",
                        "enum": [False],
                    },
                    "reason": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "null"},
                        ],
                    },
                },
            },
        },
    }


class LLMService:
    """Generate text using a configured OpenAI-compatible chat completion API.

    The OpenAI client is created once for each service instance. Configuration
    is loaded from the project-root ``.env`` file by default; an alternate
    dotenv file may be supplied for testing or other local configurations.
    """

    def __init__(self, env_file: Path | None = None) -> None:
        """Load configuration and initialize the SDK client once.

        Args:
            env_file: Optional path to a dotenv file. Defaults to the
                ``.env`` file at the project root.

        Raises:
            LLMConfigurationError: If ``OPENAI_API_KEY`` is not configured.
        """
        load_dotenv(dotenv_path=env_file if env_file is not None else _DEFAULT_ENV_FILE)

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            logger.error("LLM configuration is missing OPENAI_API_KEY.")
            raise LLMConfigurationError(
                "OPENAI_API_KEY is missing. Add it to the project-root .env file."
            )

        self._model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()

        client_options: dict[str, str] = {
            "api_key": api_key,
            "base_url": base_url or _DEFAULT_BASE_URL,
        }

        self._client = OpenAI(**client_options)

    def generate_response(
        self,
        prompt: str,
        *,
        response_format: dict[str, object] | None = None,
    ) -> str:
        """Generate a text response for a user prompt.

        Args:
            prompt: The message to send to the configured chat model.

        Returns:
            The generated response text with surrounding whitespace removed.

        Raises:
            LLMAuthenticationError: If the provider rejects the API key.
            LLMConnectionError: If a connection to the provider cannot be made.
            LLMAPIError: If the API request fails or returns no usable text.
        """
        try:
            request_format = (
                response_format
                if response_format is not None
                else {"type": "json_object"}
            )
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=request_format,
                )
            except APIError:
                if (
                    isinstance(request_format, dict)
                    and request_format.get("type") == "json_schema"
                ):
                    logger.warning(
                        "The LLM provider rejected strict JSON Schema; "
                        "retrying with JSON object mode."
                    )
                    response = self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        response_format={"type": "json_object"},
                    )
                else:
                    raise
        except AuthenticationError:
            logger.error("LLM authentication failed.")
            raise LLMAuthenticationError(
                "LLM authentication failed. Check the configured API key."
            ) from None
        except APIConnectionError:
            logger.error("Could not connect to the LLM provider.")
            raise LLMConnectionError(
                "Could not connect to the LLM provider. Check the network and base URL."
            ) from None
        except APIError:
            logger.error("The LLM provider returned an API error.")
            raise LLMAPIError(
                "The LLM API request failed. Check the provider configuration and try again."
            ) from None

        try:
            content = response.choices[0].message.content
        except IndexError:
            logger.error("The LLM provider returned no response choices.")
            raise LLMAPIError("The LLM API returned no response choices.") from None

        if not content or not content.strip():
            logger.error("The LLM provider returned an empty response.")
            raise LLMAPIError("The LLM API returned an empty response.")

        return content.strip()