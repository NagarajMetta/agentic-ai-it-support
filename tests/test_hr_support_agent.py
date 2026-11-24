from unittest.mock import Mock

import pytest

from app.agents import HRSupportAgent, RAGKnowledgeAgent
from app.services.llm_service import LLMAPIError


@pytest.mark.parametrize(
    ("question", "source", "evidence", "answer"),
    [
        (
            "What should I do if I am too sick to work?",
            "hr/leave_policy.md",
            "Notify your manager as soon as reasonably practical and record the leave in the HR portal.",
            "Notify your manager and record the leave in the HR portal.",
        ),
        (
            "How many days can I work from home?",
            "hr/work_from_home_policy.md",
            "Employees may request up to two work-from-home days per week, subject to manager approval.",
            "You may request up to two days per week, subject to approval.",
        ),
    ],
    ids=["sick-leave", "work-from-home"],
)
def test_hr_agent_answers_with_relevant_hr_context(
    question, source, evidence, answer
):
    chunk = {
        "id": "hr-chunk-001",
        "text": evidence,
        "metadata": {"category": "hr", "source": source},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = answer
    agent = HRSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    result = agent.answer(question)

    assert result == {"answer": answer, "sources": [chunk]}
    retrieval_service.search.assert_called_once_with(question, category="hr")
    prompt = llm_service.generate_response.call_args.args[0]
    assert evidence in prompt
    assert source in prompt
    assert "HR Support Agent" in prompt


def test_hr_agent_handles_no_relevant_evidence_without_calling_llm():
    retrieval_service = Mock()
    retrieval_service.search.return_value = []
    llm_service = Mock()
    agent = HRSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    result = agent.answer("Is office parking free?")

    assert result["sources"] == []
    assert "could not find sufficiently relevant information" in result["answer"]
    retrieval_service.search.assert_called_once_with(
        "Is office parking free?", category="hr"
    )
    llm_service.generate_response.assert_not_called()


def test_hr_agent_propagates_llm_failure():
    chunk = {
        "id": "hr-chunk-001",
        "text": "Submit planned leave through the HR portal.",
        "metadata": {"category": "hr", "source": "hr/leave_policy.md"},
        "distance": 0.2,
        "similarity": 0.8,
    }
    retrieval_service = Mock()
    retrieval_service.search.return_value = [chunk]
    llm_service = Mock()
    llm_service.generate_response.side_effect = LLMAPIError(
        "The LLM API request failed."
    )
    agent = HRSupportAgent(
        RAGKnowledgeAgent(retrieval_service, llm_service)
    )

    with pytest.raises(LLMAPIError, match="LLM API request failed"):
        agent.answer("How do I request leave?")

    llm_service.generate_response.assert_called_once()
