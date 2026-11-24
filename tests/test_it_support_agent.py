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
            "Open the company identity portal and select Forgot password.",
            "Use the company identity portal to reset it.",
        ),
        (
            "My VPN will not connect. What should I check?",
            "it/vpn_support.md",
            "Confirm internet access, then reopen NovaConnect and retry.",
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
    llm_service.generate_response.return_value = answer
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
        "text": "Restart NovaConnect and try again.",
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
