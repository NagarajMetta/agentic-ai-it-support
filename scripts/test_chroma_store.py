
def main() -> None:
    """Create a sample embedding and store it in the local ChromaDB collection."""
    from app.services.embedding_client import EMBEDDING_MODEL, client
    from app.ingestion.chroma_store import ChromaStore

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input="How do I reset my company password?",
    )

    embedding = response.data[0].embedding

    store = ChromaStore()
    store.add_document(
        document_id="IT-PASSWORD-001",
        text="Employees can reset their password through the company identity portal.",
        embedding=embedding,
        metadata={
            "category": "it",
            "source": "it/password_reset.md",
        },
    )

    print("ChromaDB record count:", store.get_count())


if __name__ == "__main__":
    main()
