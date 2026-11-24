
from app.ingestion.document_loader import DocumentLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.text_chunker import TextChunker


# Step 1: Load Markdown documents
loader = DocumentLoader()
documents = loader.load_documents()

print("Documents loaded:", len(documents))


# Step 2: Initialize cleaner and chunker
cleaner = TextCleaner()

chunker = TextChunker(
    chunk_size=1000,
    chunk_overlap=150
)


# Step 3: Process each document
all_chunks = []

for document in documents:

    # Clean document content
    cleaned_text = cleaner.clean(document.content)

    # Split into chunks
    chunks = chunker.chunk_text(cleaned_text)

    # Preserve metadata for every chunk
    for index, chunk in enumerate(chunks):

        chunk_record = {
            "id": f"{document.source}::chunk-{index}",
            "text": chunk,
            "metadata": {
                "category": document.category,
                "source": document.source,
                "filename": document.filename,
                "chunk_index": index
            }
        }

        all_chunks.append(chunk_record)


# Step 4: Display results
print("\nText Processing Summary")
print("-----------------------")

print("Documents processed:", len(documents))
print("Total chunks generated:", len(all_chunks))

for chunk in all_chunks[:5]:

    print("\nChunk ID:", chunk["id"])
    print("Category:", chunk["metadata"]["category"])
    print("Source:", chunk["metadata"]["source"])
    print("Chunk index:", chunk["metadata"]["chunk_index"])
    print("Chunk length:", len(chunk["text"]))

    print("Content preview:")
    print(chunk["text"][:200])

    print("-----------------------")
