
from unittest.mock import Mock

import pytest

from app.services.retrieval_service import RetrievalService


@pytest.fixture
def retrieval_service():

    service = RetrievalService.__new__(RetrievalService)

    service.top_k = 3
    service.min_similarity = 0.40

    service.embedding_service = Mock()
    service.store = Mock()

    service.embedding_service.generate_embeddings.return_value = [
        [0.1, 0.2, 0.3]
    ]

    service.store.collection.query.return_value = {
        "ids": [["chunk-001"]],
        "documents": [["Employees can reset passwords through the portal."]],
        "metadatas": [[{
            "category": "it",
            "source": "it/password_reset.md"
        }]],
        "distances": [[0.15]]
    }

    return service


def test_search_returns_relevant_chunk(retrieval_service):

    results = retrieval_service.search(
        "How can I reset my password?"
    )

    assert len(results) == 1
    assert results[0]["id"] == "chunk-001"
    assert results[0]["metadata"]["category"] == "it"


def test_search_calculates_cosine_similarity(retrieval_service):

    results = retrieval_service.search(
        "How can I reset my password?"
    )

    assert results[0]["similarity"] == pytest.approx(0.85)


@pytest.mark.parametrize("category", ["it", "hr"])
def test_search_applies_category_filter(retrieval_service, category):
    retrieval_service.store.collection.query.return_value["metadatas"][0][0][
        "category"
    ] = category

    retrieval_service.search(
        "How can I reset my password?",
        category=category
    )

    call_kwargs = (
        retrieval_service.store.collection.query.call_args.kwargs
    )

    assert call_kwargs["where"] == {"category": category}


def test_empty_question_raises_error(retrieval_service):

    with pytest.raises(ValueError):
        retrieval_service.search("   ")


def test_invalid_category_raises_error(retrieval_service):

    with pytest.raises(ValueError):
        retrieval_service.search(
            "How do I reset my password?",
            category="finance"
        )


def test_no_results_returns_empty_list(retrieval_service):

    retrieval_service.store.collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

    results = retrieval_service.search(
        "How do I reset my password?"
    )

    assert results == []


def test_search_filters_irrelevant_chunk_below_threshold(retrieval_service):
    retrieval_service.store.collection.query.return_value = {
        "ids": [["relevant", "irrelevant"]],
        "documents": [["Relevant text.", "Irrelevant text."]],
        "metadatas": [[
            {"category": "it", "source": "it/relevant.md"},
            {"category": "it", "source": "it/irrelevant.md"},
        ]],
        "distances": [[0.15, 0.65]],
    }

    results = retrieval_service.search("How do I reset my password?")

    assert [result["id"] for result in results] == ["relevant"]
    assert results[0]["similarity"] > retrieval_service.min_similarity


def test_search_returns_empty_when_all_chunks_are_below_threshold(
    retrieval_service,
):
    retrieval_service.store.collection.query.return_value["distances"] = [
        [0.61]
    ]

    results = retrieval_service.search("Unrelated question")

    assert results == []


def test_min_similarity_default_and_constructor_override(monkeypatch):
    monkeypatch.setattr(
        "app.services.retrieval_service.EmbeddingService", Mock
    )
    monkeypatch.setattr(
        "app.services.retrieval_service.ChromaStore", Mock
    )

    default_service = RetrievalService()
    configured_service = RetrievalService(min_similarity=0.75)

    assert default_service.min_similarity == pytest.approx(0.40)
    assert configured_service.min_similarity == pytest.approx(0.75)

    configured_service.embedding_service.generate_embeddings.return_value = [
        [0.1, 0.2, 0.3]
    ]
    configured_service.store.collection.query.return_value = {
        "ids": [["chunk-001"]],
        "documents": [["Weakly related content."]],
        "metadatas": [[{"category": "it", "source": "it/example.md"}]],
        "distances": [[0.35]],
    }

    results = configured_service.search("A question")
    assert results == []
