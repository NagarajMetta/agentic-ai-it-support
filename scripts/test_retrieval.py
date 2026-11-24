
from app.services.retrieval_service import RetrievalService


def main():

    retrieval = RetrievalService(
    top_k=3,
    min_similarity=0.40
)

    questions = [
        "How do I reset my company password?",
        "I cannot connect to the VPN",
        "How many sick leaves are available?",
        "What is the work-from-home policy?",
        "Does the company provide free parking?",
    ]

    for question_number, question in enumerate(questions, start=1):
        print(f"\n{'=' * 60}")
        print(f"Question {question_number}: {question}")

        results = retrieval.search(question)
        print(f"Retrieved chunks: {len(results)}")

        if not results:
            print("No matching documents found.")
            continue

        for result_number, result in enumerate(results, start=1):
            content = result["text"]
            content_preview = (
                content if len(content) <= 300 else content[:297] + "..."
            )

            print(f"\nResult {result_number}")
            print("Document ID:", result["id"])
            print("Category:", result["metadata"]["category"])
            print("Source:", result["metadata"]["source"])
            print("Distance:", round(result["distance"], 4))
            print("Similarity:", round(result["similarity"], 4))
            print("Content preview:", content_preview)

    print(f"\n{'=' * 60}")
    print("\nRetrieval test completed!")


if __name__ == "__main__":
    main()
