
from pathlib import Path

import chromadb


class ChromaStore:
    """
    Persistent ChromaDB storage for IT support knowledge.

    Supports:
    - Single document insertion
    - Batch upsert
    - Source-based lookup
    - Stale chunk deletion
    - Record counting
    """

    def __init__(
        self,
        persist_directory=None,
        collection_name="it_support_knowledge"
    ):

        # Locate the project root.
        project_root = Path(__file__).resolve().parents[2]

        if persist_directory is None:
            persist_directory = project_root / "vector_store"

        self.persist_directory = str(persist_directory)

        # Initialize persistent ChromaDB.
        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        # Get or create the collection.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_document(
        self,
        document_id,
        text,
        embedding,
        metadata
    ):
        """Insert or update one document."""

        self.collection.upsert(
            ids=[document_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[metadata]
        )

    def upsert_documents(
        self,
        ids,
        texts,
        embeddings,
        metadatas
    ):
        """Insert or update multiple chunks."""

        if not ids:
            return

        if not (
            len(ids) == len(texts)
            == len(embeddings) == len(metadatas)
        ):
            raise ValueError(
                "IDs, texts, embeddings and metadata "
                "must have the same length"
            )

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def get_ids_by_source(self, source):
        """Return all stored IDs belonging to one source file."""

        result = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        return result["ids"]

    def get_all_sources(self):
        """Return all distinct source paths in the collection."""

        result = self.collection.get(
            include=["metadatas"]
        )

        sources = {
            metadata["source"]
            for metadata in result["metadatas"]
            if metadata and metadata.get("source")
        }

        return sources

    def delete_by_ids(self, document_ids):
        """Delete records using their IDs."""

        if document_ids:
            self.collection.delete(ids=document_ids)

    def delete_by_source(self, source):
        """Delete every record belonging to one source file."""

        self.collection.delete(
            where={"source": source}
        )

    def get_count(self):
        """Return the number of stored records."""

        return self.collection.count()
