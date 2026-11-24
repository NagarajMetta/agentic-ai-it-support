
from app.ingestion.document_loader import DocumentLoader


# Initialize document loader
loader = DocumentLoader()

# Load documents
documents = loader.load_documents()

# Display summary
print("\nKnowledge Base Loading Summary")
print("--------------------------------")

print("Total documents loaded:", len(documents))

for document in documents:

    print("\nFilename:", document.filename)
    print("Category:", document.category)
    print("Source:", document.source)
    print("Content length:", len(document.content))

    print("Content preview:")
    print(document.content[:150])
    print("--------------------------------")
