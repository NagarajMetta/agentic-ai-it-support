
from app.services.embedding_service import EmbeddingService


# Initialize embedding service
embedding_service = EmbeddingService(batch_size=2)


# Sample text chunks
texts = [
    "Employees can reset their password through the identity portal.",
    "Employees must contact IT support if password recovery fails.",
    "Employees can request VPN access through the software access portal."
]


# Generate embeddings
embeddings = embedding_service.generate_embeddings(texts)


# Display results
print("\nEmbedding Service Test")
print("----------------------")

print("Input text count:", len(texts))
print("Generated embedding count:", len(embeddings))

for index, embedding in enumerate(embeddings):

    print(f"\nText {index + 1}: {texts[index]}")
    print("Vector dimensions:", len(embedding))
    print("First 5 vector values:", embedding[:5])


# Basic validation
assert len(embeddings) == len(texts)

assert all(
    len(embedding) == 1536
    for embedding in embeddings
)

print("\nEmbedding service test passed!")
