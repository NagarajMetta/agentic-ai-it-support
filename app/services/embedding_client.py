"""OpenAI embedding client configured from the project environment."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_BASE_URL = "https://api.openai.com/v1"
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
BASE_URL = (os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL") or "").strip()
EMBEDDING_MODEL = (
    os.getenv("OPENAI_EMBEDDING_MODEL")
    or os.getenv("EMBEDDING_MODEL")
    or "text-embedding-3-small"
)

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env")

client_config: dict[str, str] = {
    "api_key": API_KEY,
    "base_url": BASE_URL or DEFAULT_BASE_URL,
}

client = OpenAI(**client_config)