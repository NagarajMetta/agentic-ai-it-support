
from app.services.embedding_client import client, EMBEDDING_MODEL


class EmbeddingService:
    """
    Generates vector embeddings for text using the configured
    OpenAI-compatible embedding API.
    """

    def __init__(self, batch_size: int = 50):

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.client = client
        self.model = EMBEDDING_MODEL
        self.batch_size = batch_size

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Returns embeddings in the same order as the input texts.
        """

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Input texts cannot contain empty values")

        all_embeddings = []

        # Process texts in smaller batches.
        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )

            # Sort by API response index to preserve input order.
            sorted_results = sorted(
                response.data,
                key=lambda item: item.index
            )

            batch_embeddings = [
                item.embedding for item in sorted_results
            ]

            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    "Embedding API returned an unexpected number of vectors"
                )

            all_embeddings.extend(batch_embeddings)

        return all_embeddings
