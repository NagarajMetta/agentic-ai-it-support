def main() -> None:
    """Check that the configured embedding endpoint and API key are working."""
    import os

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
    embedding_model = (
        os.getenv("OPENAI_EMBEDDING_MODEL")
        or os.getenv("EMBEDDING_MODEL")
        or "text-embedding-3-small"
    )

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in .env")

    client_config = {
        "api_key": api_key,
        "base_url": (base_url or "").strip() or "https://api.openai.com/v1",
    }

    client = OpenAI(**client_config)
    response = client.embeddings.create(
        model=embedding_model,
        input="How do I reset my company password?",
    )

    embedding = response.data[0].embedding
    print("Embedding test successful!")
    print("Model:", embedding_model)
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])


if __name__ == "__main__":
    main()
