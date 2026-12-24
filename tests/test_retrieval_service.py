from unittest.mock import Mock, patch

import pytest

from app.services.retrieval_service import RetrievalService


def build_service(
    *,
    top_k: int = 3,
    min_similarity: float | None = 0.40,
) -> tuple[RetrievalService, Mock, Mock]:
    with (
        patch(
            "app.services.retrieval_service.EmbeddingService"
        ) as embedding_class,
        patch(
            "app.services.retrieval_service.ChromaStore"
        ) as store_class,
    ):
        embedding_service = Mock()
        store = Mock()
        embedding_class.return_value = embedding_service
        store_class.return_value = store
        service = RetrievalService(
            top_k=top_k,
            min_similarity=min_similarity,
        )
    return service, embedding_service, store


def chroma_response(
    *,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, str]],
    distances: list[float],
) -> dict[str, list[list[object]]]:
    return {
        "ids": [ids],
        "documents": [documents],
        "metadatas": [metadatas],
        "distances": [distances],
    }


def test_valid_query_returns_expected_documents() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.1, 0.2]]
    store.collection.query.return_value = chroma_response(
        ids=["password-reset"],
        documents=["Use the password reset page."],
        metadatas=[{
            "category": "it",
            "source": "it/password_reset.md",
        }],
        distances=[0.18],
    )

    results = service.search("How do I reset my password?")

    assert results == [{
        "id": "password-reset",
        "text": "Use the password reset page.",
        "metadata": {
            "category": "it",
            "source": "it/password_reset.md",
        },
        "distance": 0.18,
        "similarity": pytest.approx(0.82),
    }]
    embedding_service.generate_embeddings.assert_called_once_with([
        "How do I reset my password?"
    ])


@pytest.mark.parametrize("query", ["", "   ", None])
def test_empty_or_invalid_query_is_rejected(query: object) -> None:
    service, embedding_service, store = build_service()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.search(query)

    embedding_service.generate_embeddings.assert_not_called()
    store.collection.query.assert_not_called()


@pytest.mark.parametrize("category", ["payroll", "IT", 123])
def test_invalid_category_is_rejected(category: object) -> None:
    service, embedding_service, store = build_service()

    with pytest.raises(ValueError, match="Category must be 'it' or 'hr'"):
        service.search("A question", category=category)

    embedding_service.generate_embeddings.assert_not_called()
    store.collection.query.assert_not_called()


@pytest.mark.parametrize("category", ["it", "hr"])
def test_category_filter_is_passed_to_chroma(category: str) -> None:
    service, embedding_service, store = build_service(top_k=5)
    embedding_service.generate_embeddings.return_value = [[0.3]]
    store.collection.query.return_value = chroma_response(
        ids=[],
        documents=[],
        metadatas=[],
        distances=[],
    )

    assert service.search("A relevant question", category=category) == []
    store.collection.query.assert_called_once_with(
        query_embeddings=[[0.3]],
        n_results=5,
        where={"category": category},
        include=["documents", "metadatas", "distances"],
    )


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_must_be_positive(top_k: int) -> None:
    with (
        patch("app.services.retrieval_service.EmbeddingService"),
        patch("app.services.retrieval_service.ChromaStore"),
        pytest.raises(ValueError, match="top_k must be greater than zero"),
    ):
        RetrievalService(top_k=top_k)


def test_top_k_limit_is_passed_to_chroma() -> None:
    service, embedding_service, store = build_service(top_k=1)
    embedding_service.generate_embeddings.return_value = [[0.4]]
    store.collection.query.return_value = chroma_response(
        ids=["only-result"],
        documents=["The only result."],
        metadatas=[{"category": "it", "source": "it/guide.md"}],
        distances=[0.25],
    )

    results = service.search("VPN help")

    assert len(results) == 1
    assert store.collection.query.call_args.kwargs["n_results"] == 1


def test_cosine_distance_is_converted_to_similarity() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=["vpn-guide"],
        documents=["VPN connection guidance."],
        metadatas=[{"category": "it"}],
        distances=[0.25],
    )

    result = service.search("How do I fix VPN?")

    assert result[0]["distance"] == 0.25
    assert result[0]["similarity"] == 0.75


def test_similarity_below_default_threshold_is_filtered() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=["weak-result", "strong-result"],
        documents=["Weak evidence.", "Strong evidence."],
        metadatas=[{"category": "it"}, {"category": "it"}],
        distances=[0.61, 0.20],
    )

    results = service.search("Password reset")

    assert [result["id"] for result in results] == ["strong-result"]


def test_custom_similarity_threshold_is_supported() -> None:
    service, embedding_service, store = build_service(
        min_similarity=0.80,
    )
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=["at-limit", "below-limit"],
        documents=["At limit.", "Below limit."],
        metadatas=[{"category": "it"}, {"category": "it"}],
        distances=[0.20, 0.21],
    )

    results = service.search("Relevant query")

    assert [result["id"] for result in results] == ["at-limit"]


def test_disabled_similarity_threshold_keeps_results() -> None:
    service, embedding_service, store = build_service(
        min_similarity=None,
    )
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=["weak-result"],
        documents=["Weak evidence."],
        metadatas=[{"category": "it"}],
        distances=[0.95],
    )

    results = service.search("Relevant query")

    assert len(results) == 1
    assert results[0]["similarity"] == pytest.approx(0.05)


def test_no_retrieved_documents_returns_empty_list() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=[],
        documents=[],
        metadatas=[],
        distances=[],
    )

    assert service.search("No matching knowledge") == []


def test_malformed_chroma_response_missing_ids_raises_key_error() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = {
        "documents": [["Text"]],
        "metadatas": [[{"category": "it"}]],
        "distances": [[0.20]],
    }

    with pytest.raises(KeyError, match="ids"):
        service.search("A query")


def test_malformed_chroma_response_arrays_are_zip_truncated() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.return_value = chroma_response(
        ids=["id-one", "id-two"],
        documents=["Only one document"],
        metadatas=[{"category": "it"}],
        distances=[0.20],
    )

    results = service.search("A query")

    assert len(results) == 1
    assert results[0]["id"] == "id-one"


def test_embedding_exception_is_propagated() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.side_effect = RuntimeError(
        "embedding failure"
    )

    with pytest.raises(RuntimeError, match="embedding failure"):
        service.search("A query")

    store.collection.query.assert_not_called()


def test_chroma_exception_is_propagated() -> None:
    service, embedding_service, store = build_service()
    embedding_service.generate_embeddings.return_value = [[0.5]]
    store.collection.query.side_effect = RuntimeError("chroma failure")

    with pytest.raises(RuntimeError, match="chroma failure"):
        service.search("A query")
