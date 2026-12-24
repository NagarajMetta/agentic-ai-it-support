import json
from unittest.mock import Mock

import pytest

from app.agents import ITSupportAgent, RAGKnowledgeAgent
from app.services.llm_service import LLMAPIError


@pytest.mark.parametrize(
    ("question", "source", "evidence", "answer"),
    [
        (
            "How do I reset my password?",
            "it/password_reset.md",
            "Reset your password by opening the company identity portal "
            "and selecting Forgot password.",
            "Use the company identity portal to reset it.",
        ),
        (
            "My VPN will not connect. What should I check?",
            "it/vpn_support.md",
            "For VPN connection problems, confirm internet access, "
            "then reopen NovaConnect and retry if it will not connect.",
            "Check your internet connection and retry NovaConnect.",
        ),
    ],
    ids=["password-reset", "vpn-troubleshooting"],
)
def test_it_agent_answers_with_relevant_it_context(
    question, source, evidence, answer
):
    chunk = {
        "id": "it-chunk-001",
        "text": evidence,
        "metadata": {"category": "it", "source": source},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = json.dumps({
        "answer": answer,
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["it-chunk-001"],
        "is_abstention": False,
        "reason": None,
    })
    agent = ITSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    result = agent.answer(question)

    assert result == {"answer": answer, "sources": [chunk]}
    retrieval_service.search.assert_called_once_with(question, category="it")
    prompt = llm_service.generate_response.call_args.args[0]
    assert evidence in prompt
    assert source in prompt
    assert "IT Support Agent" in prompt
    assert '"cited_source_ids"' in prompt
    assert "it-chunk-001" in prompt


def test_it_agent_handles_no_relevant_evidence_without_calling_llm():
    retrieval_service = Mock()
    retrieval_service.search.return_value = []
    llm_service = Mock()
    agent = ITSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    result = agent.answer("How do I access the office free parking?")

    assert result["sources"] == []
    assert "could not find sufficiently relevant information" in result["answer"]
    retrieval_service.search.assert_called_once_with(
        "How do I access the office free parking?", category="it"
    )
    llm_service.generate_response.assert_not_called()


def test_it_agent_propagates_llm_failure():
    chunk = {
        "id": "it-chunk-001",
        "text": "For VPN connection problems, restart NovaConnect and try to connect again.",
        "metadata": {"category": "it", "source": "it/vpn_support.md"},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.side_effect = LLMAPIError(
        "The LLM API request failed."
    )
    agent = ITSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    with pytest.raises(LLMAPIError, match="LLM API request failed"):
        agent.answer("My VPN will not connect.")

    llm_service.generate_response.assert_called_once()


def test_it_agent_returns_validation_failed_typed_outcome():
    chunk = {
        "id": "it-chunk-001",
        "text": "For VPN connection problems, restart NovaConnect and try to connect again.",
        "metadata": {"category": "it", "source": "it/vpn_support.md"},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = json.dumps({
        "answer": "Restart NovaConnect.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["unknown-chunk"],
        "is_abstention": False,
        "reason": None,
    })
    agent = ITSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    outcome = agent.answer_with_outcome("My VPN will not connect.")

    assert outcome["status"] == "validation_failed"
    assert outcome["sources"] == [chunk]
    assert outcome["grounded_response"] is None
    assert outcome["response_validation"]["valid"] is False
    assert "Restart NovaConnect." not in outcome["answer"]
    retrieval_service.search.assert_called_once_with(
        "My VPN will not connect.", category="it"
    )


def test_it_agent_returns_answered_typed_outcome_with_citation():
    chunk = {
        "id": "it-chunk-001",
        "text": "Reset your password by opening the company identity portal and selecting Forgot password.",
        "metadata": {"category": "it", "source": "it/password_reset.md"},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = json.dumps({
        "answer": "Use the company identity portal.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["it-chunk-001"],
        "is_abstention": False,
        "reason": None,
    })
    agent = ITSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    outcome = agent.answer_with_outcome("How do I reset my password?")

    assert outcome["status"] == "answered"
    assert outcome["answer"] == "Use the company identity portal."
    assert outcome["sources"] == [chunk]
    assert outcome["grounded_response"]["cited_source_ids"] == [
        "it-chunk-001"
    ]
    assert outcome["response_validation"]["valid"] is True
