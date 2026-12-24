from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services.embedding_service import EmbeddingService


def make_response(items):
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=embedding)
            for index, embedding in items
        ]
    )


def test_valid_single_embedding_request():
    service = EmbeddingService()
    service.client = Mock()
    service.client.embeddings.create.return_value = make_response([
        (0, [0.1, 0.2, 0.3]),
    ])

    result = service.generate_embeddings(["password reset"])

    assert result == [[0.1, 0.2, 0.3]]
    service.client.embeddings.create.assert_called_once_with(
        model=service.model,
        input=["password reset"],
    )


def test_valid_batch_embedding_request():
    service = EmbeddingService(batch_size=2)
    service.client = Mock()
    service.client.embeddings.create.side_effect = [
        make_response([
            (0, [0.1]),
            (1, [0.2]),
        ]),
        make_response([
            (0, [0.3]),
        ]),
    ]

    result = service.generate_embeddings(["one", "two", "three"])

    assert result == [[0.1], [0.2], [0.3]]
    assert service.client.embeddings.create.call_count == 2
    service.client.embeddings.create.assert_any_call(
        model=service.model,
        input=["one", "two"],
    )
    service.client.embeddings.create.assert_any_call(
        model=service.model,
        input=["three"],
    )


def test_empty_input_returns_empty_list_without_api_call():
    service = EmbeddingService()
    service.client = Mock()

    assert service.generate_embeddings([]) == []
    service.client.embeddings.create.assert_not_called()


@pytest.mark.parametrize("texts", [[""], ["   "], ["valid", ""]])
def test_empty_or_whitespace_text_is_rejected(texts):
    service = EmbeddingService()
    service.client = Mock()

    with pytest.raises(ValueError, match="cannot contain empty values"):
        service.generate_embeddings(texts)

    service.client.embeddings.create.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
def test_batch_size_must_be_positive(batch_size):
    with pytest.raises(ValueError, match="batch_size must be greater than zero"):
        EmbeddingService(batch_size=batch_size)


def test_results_are_sorted_by_response_index_before_flattening():
    service = EmbeddingService(batch_size=3)
    service.client = Mock()
    service.client.embeddings.create.return_value = make_response([
        (2, [0.3]),
        (0, [0.1]),
        (1, [0.2]),
    ])

    result = service.generate_embeddings(["first", "second", "third"])

    assert result == [[0.1], [0.2], [0.3]]


def test_embedding_api_exception_is_propagated():
    service = EmbeddingService()
    service.client = Mock()
    service.client.embeddings.create.side_effect = RuntimeError(
        "provider failure"
    )

    with pytest.raises(RuntimeError, match="provider failure"):
        service.generate_embeddings(["password reset"])


def test_too_few_embedding_results_is_rejected():
    service = EmbeddingService(batch_size=2)
    service.client = Mock()
    service.client.embeddings.create.return_value = make_response([
        (0, [0.1]),
    ])

    with pytest.raises(
        RuntimeError,
        match="unexpected number of vectors",
    ):
        service.generate_embeddings(["one", "two"])


def test_too_many_embedding_results_is_rejected():
    service = EmbeddingService(batch_size=1)
    service.client = Mock()
    service.client.embeddings.create.return_value = make_response([
        (0, [0.1]),
        (1, [0.2]),
    ])

    with pytest.raises(
        RuntimeError,
        match="unexpected number of vectors",
    ):
        service.generate_embeddings(["one"])


def test_missing_response_data_is_not_silently_accepted():
    service = EmbeddingService()
    service.client = Mock()
    service.client.embeddings.create.return_value = SimpleNamespace(data=None)

    with pytest.raises(TypeError):
        service.generate_embeddings(["password reset"])
