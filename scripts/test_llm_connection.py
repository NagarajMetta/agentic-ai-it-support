"""
Test connectivity to the LLM used in the SupportDesk-RAG-Workshop.

Expected configuration in the project-root .env file:
    OPENAI_API_KEY=your_api_key
    OPENAI_MODEL=gpt-4o-mini
    OPENAI_BASE_URL=   # Optional; leave empty for the official OpenAI API.

This uses the OpenAI Python SDK. It works with the official OpenAI API and
with providers that expose an OpenAI-compatible Chat Completions API.

Do not assume an IK-issued key works with this client until IK confirms the
provider and API compatibility.
"""

import os
import sys

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI


def main() -> int:
    # Load .env from the project root (the parent of this scripts directory).
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(project_root, ".env")
    load_dotenv(env_path)

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()

    if not api_key:
        print("Configuration error: OPENAI_API_KEY is missing.")
        print(f"Add it to your local .env file: {env_path}")
        return 1

    # If OPENAI_BASE_URL is empty, the SDK uses its default OpenAI endpoint.
    client_options = {
        "api_key": api_key,
        "base_url": base_url or "https://api.openai.com/v1",
    }

    client = OpenAI(**client_options)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "In two short sentences, explain what an IT support "
                        "assistant does."
                    ),
                }
            ],
            temperature=0.2,
        )

        answer = response.choices[0].message.content
        if not answer:
            print("The API request succeeded, but the response contained no text.")
            return 1

        print("LLM API connection successful.")
        print(f"Model: {model}")
        print("\nResponse:")
        print(answer.strip())
        return 0

    except AuthenticationError:
        print("Authentication failed. Check that the API key is valid for this provider.")
    except APIConnectionError:
        print("Could not connect. Check the network and OPENAI_BASE_URL.")
    except APIStatusError as exc:
        print(f"LLM API returned HTTP {exc.status_code}.")
        print("Check the provider's endpoint, model name, API permissions, and quota.")
    except Exception as exc:
        print(f"Unexpected error: {type(exc).__name__}: {exc}")

    return 1


if __name__ == "__main__":
    sys.exit(main())
