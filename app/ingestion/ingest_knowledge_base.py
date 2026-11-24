
import hashlib

from app.ingestion.document_loader import DocumentLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.text_chunker import TextChunker
from app.ingestion.chroma_store import ChromaStore
from app.services.embedding_service import EmbeddingService


class KnowledgeBaseIngestion:
    """
    Complete knowledge-base ingestion pipeline.

    Loads Markdown documents, cleans text, creates chunks,
    generates embeddings and stores them in ChromaDB.
    """

    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=150,
        embedding_batch_size=50
    ):

        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()

        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        self.embedding_service = EmbeddingService(
            batch_size=embedding_batch_size
        )

        self.store = ChromaStore()

    @staticmethod
    def generate_chunk_id(source, chunk_index):
        """
        Generate a deterministic ID for each chunk.

        The same source and chunk index always produce
        the same ID.
        """

        source_hash = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()[:16]

        return f"{source_hash}-chunk-{chunk_index:05d}"

    def ingest(self):

        print("\nStarting knowledge-base ingestion...")
        print("-------------------------------------")

        # Step 1: Load documents.
        documents = self.loader.load_documents()

        if not documents:
            print("No Markdown documents found.")
            return

        print("Documents loaded:", len(documents))

        current_sources = {
            document.source for document in documents
        }

        total_chunks = 0
        total_updated = 0

        # Step 2: Process each document.
        for document in documents:

            print(f"\nProcessing: {document.source}")

            # Clean text.
            cleaned_text = self.cleaner.clean(
                document.content
            )

            # Generate chunks.
            chunks = self.chunker.chunk_text(cleaned_text)

            if not chunks:
                print("No chunks generated. Skipping.")
                continue

            # Prepare deterministic IDs and metadata.
            chunk_ids = []
            chunk_metadata = []

            for index, chunk in enumerate(chunks):

                chunk_ids.append(
                    self.generate_chunk_id(
                        document.source,
                        index
                    )
                )

                chunk_metadata.append({
                    "category": document.category,
                    "source": document.source,
                    "filename": document.filename,
                    "chunk_index": index
                })

            # Step 3: Generate embeddings.
            embeddings = (
                self.embedding_service.generate_embeddings(
                    chunks
                )
            )

            # Step 4: Upsert all current chunks.
            self.store.upsert_documents(
                ids=chunk_ids,
                texts=chunks,
                embeddings=embeddings,
                metadatas=chunk_metadata
            )

            # Step 5: Remove obsolete chunks from this source.
            existing_ids = self.store.get_ids_by_source(
                document.source
            )

            current_ids = set(chunk_ids)

            stale_ids = [
                existing_id
                for existing_id in existing_ids
                if existing_id not in current_ids
            ]

            self.store.delete_by_ids(stale_ids)

            total_chunks += len(chunks)
            total_updated += len(stale_ids)

            print("Chunks generated:", len(chunks))
            print("Obsolete chunks removed:", len(stale_ids))

        # Step 6: Remove records for source files that
        # no longer exist in the loaded knowledge base.
        stored_sources = self.store.get_all_sources()

        deleted_sources = stored_sources - current_sources

        for source in deleted_sources:

            self.store.delete_by_source(source)

            print(
                f"Removed deleted source from database: {source}"
            )

        # Step 7: Display final summary.
        print("\nIngestion completed!")
        print("--------------------")

        print("Documents processed:", len(documents))
        print("Chunks generated:", total_chunks)
        print("Obsolete chunks removed:", total_updated)
        print("Deleted source files removed:", len(deleted_sources))
        print("Final ChromaDB record count:", self.store.get_count())


if __name__ == "__main__":

    ingestion = KnowledgeBaseIngestion()

    ingestion.ingest()
