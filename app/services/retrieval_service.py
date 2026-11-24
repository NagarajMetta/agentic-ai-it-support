
from app.ingestion.chroma_store import ChromaStore
from app.services.embedding_service import EmbeddingService


class RetrievalService:
    """
    Retrieves relevant knowledge-base chunks from ChromaDB.
    """

    def __init__(self, top_k=3, min_similarity=0.40):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.top_k = top_k
        self.min_similarity = min_similarity

        self.embedding_service = EmbeddingService()
        self.store = ChromaStore()

    def search(self, question, category=None):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if category and category not in {"it", "hr"}:
            raise ValueError("Category must be 'it' or 'hr'")

        # Step 1: Generate an embedding for the question.
        query_embedding = (
            self.embedding_service.generate_embeddings(
                [question.strip()]
            )[0]
        )

        # Step 2: Prepare optional metadata filter.
        query_filter = None

        if category:
            query_filter = {"category": category}

        # Step 3: Search ChromaDB.
        results = self.store.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.top_k,
            where=query_filter,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        # Step 4: Convert ChromaDB response into
        # a simple list of result dictionaries.
        retrieved_chunks = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for document_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):

            # This is a retrieval relevance signal, not a probability that an
            # answer is correct.
            # For cosine distance, similarity = 1 - distance.
            similarity = 1.0 - distance

            if (
                self.min_similarity is not None
                and similarity < self.min_similarity
            ):
                continue

            retrieved_chunks.append({
                "id": document_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
                "similarity": similarity
            })

        return retrieved_chunks
