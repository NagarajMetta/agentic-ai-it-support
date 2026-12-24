import json
import logging
from typing import Any
from unittest.mock import Mock

import pytest

from app.agents.rag_knowledge_agent import (
    KnowledgeStatus,
    RAGKnowledgeAgent,
    make_knowledge_outcome,
)
from app.evidence_assessment import assess_evidence
from app.grounded_response_validation import (
    GroundedResponse,
    validate_grounded_response,
)

_RETRIEVAL_FAILURE = (
    "Knowledge retrieval is temporarily unavailable. Please try again later."
)
_LLM_FAILURE = (
    "Knowledge response generation is temporarily unavailable. "
    "Please try again later."
)
_VALIDATION_FAILURE = (
    "I could not safely validate a response from the available knowledge. "
    "Please try again later."
)


@pytest.fixture
def retrieved_chunk() -> dict[str, Any]:
    return {
        "id": "password-reset-1",
        "text": "Use the password reset page to choose a new password.",
        "metadata": {"category": "it", "source": "it/password_reset.md"},
        "distance": 0.18,
        "similarity": 0.82,
    }


def _structured_response(
    answer: str = "Use the password reset page.",
    cited_source_ids: list[str] | None = None,
    evidence_status: str = "SUFFICIENT",
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "evidence_status": evidence_status,
            "cited_source_ids": (
                ["password-reset-1"]
                if cited_source_ids is None
                else cited_source_ids
            ),
            "is_abstention": False,
            "reason": None,
        }
    )


@pytest.mark.parametrize(
    "status",
    [
        "answered",
        "insufficient",
        "partial",
        "validation_failed",
        "retrieval_failed",
        "llm_failed",
    ],
)
def test_knowledge_outcome_factory_supports_each_status(
    status: KnowledgeStatus,
) -> None:
    outcome = make_knowledge_outcome(status, "Safe outcome.")

    assert outcome["status"] == status
    assert outcome["answer"] == "Safe outcome."
    assert outcome["sources"] == []
    assert outcome["failure_message"] is None
    assert outcome["evidence_assessment"] is None
    assert outcome["grounded_response"] is None
    assert outcome["response_validation"] is None


def test_knowledge_outcome_reuses_existing_evidence_and_validation_types(
    retrieved_chunk: dict[str, Any],
) -> None:
    chunks = [retrieved_chunk]
    assessment = assess_evidence("How do I reset my password?", chunks)
    response: GroundedResponse = {
        "answer": "Use the password reset page.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["password-reset-1"],
        "is_abstention": False,
        "reason": None,
    }
    validation = validate_grounded_response(
        response,
        ["password-reset-1"],
        assessment,
    )

    outcome = make_knowledge_outcome(
        "answered",
        response["answer"],
        sources=chunks,
        evidence_assessment=assessment,
        grounded_response=response,
        response_validation=validation,
    )

    assert outcome["evidence_assessment"] is assessment
    assert outcome["grounded_response"] is response
    assert outcome["response_validation"] is validation


def test_answer_with_outcome_preserves_success_data(
    retrieved_chunk: dict[str, Any],
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = _structured_response()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "answered"
    assert outcome["answer"] == "Use the password reset page."
    assert outcome["sources"] == [retrieved_chunk]
    assert outcome["failure_message"] is None
    assert outcome["evidence_assessment"]["status"] == "SUFFICIENT"
    assert outcome["grounded_response"]["cited_source_ids"] == [
        "password-reset-1"
    ]
    assert outcome["response_validation"]["valid"] is True
    retrieval_service.search.assert_called_once_with(
        "How do I reset my password?",
        category=None,
    )
    llm_service.generate_response.assert_called_once()
    call_kwargs = llm_service.generate_response.call_args.kwargs
    response_format = call_kwargs["response_format"]
    assert response_format["type"] == "json_schema"
    citation_schema = (
        response_format["json_schema"]["schema"]["properties"]["cited_source_ids"]
    )
    assert citation_schema["items"]["enum"] == ["password-reset-1"]


def test_no_sources_returns_insufficient_without_calling_llm() -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = []
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("Question without matching evidence.")

    assert outcome["status"] == "insufficient"
    assert "could not find sufficiently relevant information" in outcome["answer"]
    assert outcome["sources"] == []
    assert outcome["failure_message"] is None
    assert outcome["evidence_assessment"]["status"] == "INSUFFICIENT"
    llm_service.generate_response.assert_not_called()


def test_unrelated_high_similarity_evidence_does_not_permit_generation() -> None:
    unrelated_chunk = {
        "id": "cafeteria-menu",
        "text": "The cafeteria serves lunch from eleven until two.",
        "metadata": {"source": "facilities/cafeteria.md"},
        "similarity": 0.99,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [unrelated_chunk]
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "insufficient"
    assert outcome["evidence_assessment"]["status"] == "INSUFFICIENT"
    llm_service.generate_response.assert_not_called()


def test_partial_evidence_does_not_permit_generation(
    retrieved_chunk: dict[str, Any],
) -> None:
    weak_chunk = {**retrieved_chunk, "similarity": 0.39}
    retrieval_service = Mock()
    retrieval_service.search.return_value = [weak_chunk]
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "partial"
    assert outcome["evidence_assessment"]["status"] == "PARTIAL"
    assert "only partially addresses" in outcome["answer"]
    llm_service.generate_response.assert_not_called()


def test_valid_response_can_cite_multiple_retrieved_evidence_ids(
    retrieved_chunk: dict[str, Any],
) -> None:
    second_chunk = {
        **retrieved_chunk,
        "id": "password-reset-2",
        "text": "A new password can be selected on the password reset page.",
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk, second_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = _structured_response(
        cited_source_ids=["password-reset-1", "password-reset-2"],
    )
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "answered"
    assert outcome["grounded_response"]["cited_source_ids"] == [
        "password-reset-1",
        "password-reset-2",
    ]


def test_markdown_fenced_json_response_is_tolerated(
    retrieved_chunk: dict[str, Any],
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = (
        "```json\n"
        + _structured_response()
        + "\n```"
    )
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "answered"
    assert outcome["answer"] == "Use the password reset page."
    assert outcome["response_validation"]["valid"] is True


@pytest.mark.parametrize(
    "generated_content",
    [
        _structured_response(
            answer="UNVALIDATED_SECRET_ANSWER",
            cited_source_ids=["unknown-source"],
        ),
        _structured_response(cited_source_ids=[]),
        _structured_response(cited_source_ids=["password-reset-1"] * 2),
        _structured_response(evidence_status="PARTIAL"),
        _structured_response(evidence_status="UNKNOWN"),
        "{not valid JSON",
        "",
        json.dumps({"answer": "Missing required contract fields"}),
    ],
    ids=[
        "unknown-citation",
        "missing-citations",
        "duplicate-citations",
        "status-mismatch",
        "invalid-status",
        "malformed-json",
        "empty-response",
        "malformed-contract",
    ],
)
def test_invalid_generated_responses_are_discarded(
    retrieved_chunk: dict[str, Any],
    generated_content: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = generated_content
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    with caplog.at_level(logging.WARNING):
        outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "validation_failed"
    assert outcome["answer"] == _VALIDATION_FAILURE
    assert outcome["failure_message"] == _VALIDATION_FAILURE
    assert outcome["grounded_response"] is None
    assert outcome["response_validation"]["valid"] is False
    if generated_content:
        assert generated_content not in outcome["answer"]
    assert "UNVALIDATED_SECRET_ANSWER" not in repr(outcome)
    assert "Grounded response validation failed:" in caplog.text


def test_retrieval_failure_is_classified_and_safely_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.side_effect = RuntimeError(
        "OPENAI_API_KEY=secret-retrieval-detail"
    )
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    with caplog.at_level(logging.ERROR):
        outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "retrieval_failed"
    assert outcome["answer"] == _RETRIEVAL_FAILURE
    assert outcome["failure_message"] == _RETRIEVAL_FAILURE
    assert outcome["sources"] == []
    assert "secret-retrieval-detail" not in repr(outcome)
    assert "secret-retrieval-detail" not in caplog.text
    llm_service.generate_response.assert_not_called()


def test_llm_failure_is_classified_and_safely_reported(
    retrieved_chunk: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.side_effect = RuntimeError(
        "api_key=secret-generation-detail"
    )
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    with caplog.at_level(logging.ERROR):
        outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "llm_failed"
    assert outcome["answer"] == _LLM_FAILURE
    assert outcome["failure_message"] == _LLM_FAILURE
    assert outcome["sources"] == [retrieved_chunk]
    assert outcome["evidence_assessment"]["status"] == "SUFFICIENT"
    assert "secret-generation-detail" not in repr(outcome)
    assert "secret-generation-detail" not in caplog.text
    llm_service.generate_response.assert_called_once()


def test_legacy_answer_keeps_its_existing_mapping(
    retrieved_chunk: dict[str, Any],
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = _structured_response()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    result = agent.answer("How do I reset my password?")

    assert result == {
        "answer": "Use the password reset page.",
        "sources": [retrieved_chunk],
    }


def test_legacy_answer_returns_safe_partial_outcome_without_llm(
    retrieved_chunk: dict[str, Any],
) -> None:
    weak_chunk = {**retrieved_chunk, "similarity": 0.39}
    retrieval_service = Mock()
    retrieval_service.search.return_value = [weak_chunk]
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    result = agent.answer("How do I reset my password?")

    assert result == {
        "answer": (
            "The retrieved information only partially addresses your question, "
            "so I cannot provide a reliable answer."
        ),
        "sources": [weak_chunk],
    }
    llm_service.generate_response.assert_not_called()


def test_legacy_answer_returns_safe_validation_failure_without_invalid_text(
    retrieved_chunk: dict[str, Any],
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = _structured_response(
        cited_source_ids=["unknown-source"],
    )
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    result = agent.answer("How do I reset my password?")

    assert result["sources"] == [retrieved_chunk]
    assert result["answer"] == _VALIDATION_FAILURE
    assert "Use the password reset page." not in result["answer"]


def test_legacy_answer_propagates_retrieval_failure() -> None:
    retrieval_service = Mock()
    retrieval_service.search.side_effect = RuntimeError(
        "retrieval-secret-detail"
    )
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    with pytest.raises(RuntimeError, match="retrieval-secret-detail"):
        agent.answer("How do I reset my password?")

    llm_service.generate_response.assert_not_called()


def test_legacy_answer_propagates_llm_failure(
    retrieved_chunk: dict[str, Any],
) -> None:
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.side_effect = RuntimeError(
        "llm-secret-detail"
    )
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    with pytest.raises(RuntimeError, match="llm-secret-detail"):
        agent.answer("How do I reset my password?")
