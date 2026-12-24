import json
from unittest.mock import Mock

import pytest

from app.agents import HRSupportAgent, ITSupportAgent, RAGKnowledgeAgent


@pytest.fixture
def retrieved_chunk():
    return {
        "id": "chunk-001",
        "text": "Use the company portal to reset your password.",
        "metadata": {
            "category": "it",
            "source": "it/password_reset.md",
        },
        "distance": 0.2,
        "similarity": 0.8,
    }


def test_rag_agent_generates_answer_from_retrieved_evidence(retrieved_chunk):
    retrieval_service = Mock()
    retrieval_service.search.return_value = [retrieved_chunk]
    llm_service = Mock()
    llm_service.generate_response.return_value = json.dumps({
        "answer": "Use the company portal.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["chunk-001"],
        "is_abstention": False,
        "reason": None,
    })
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    result = agent.answer("How do I reset my password?")

    assert result == {
        "answer": "Use the company portal.",
        "sources": [retrieved_chunk],
    }
    retrieval_service.search.assert_called_once_with(
        "How do I reset my password?", category=None
    )
    prompt = llm_service.generate_response.call_args.args[0]
    assert retrieved_chunk["text"] in prompt
    assert retrieved_chunk["metadata"]["source"] in prompt
    assert '"cited_source_ids"' in prompt
    assert "chunk-001" in prompt


def test_rag_agent_does_not_call_llm_without_retrieved_evidence():
    retrieval_service = Mock()
    retrieval_service.search.return_value = []
    llm_service = Mock()
    agent = RAGKnowledgeAgent(retrieval_service, llm_service)

    result = agent.answer("Question without matching evidence")

    assert result["sources"] == []
    assert "could not find sufficiently relevant information" in result["answer"]
    llm_service.generate_response.assert_not_called()


@pytest.mark.parametrize(
    ("agent_type", "category"),
    [
        (ITSupportAgent, "it"),
        (HRSupportAgent, "hr"),
    ],
)
def test_support_agents_route_to_their_category(agent_type, category):
    knowledge_agent = Mock()
    knowledge_agent.answer.return_value = {"answer": "Answer", "sources": []}
    agent = agent_type(knowledge_agent)

    result = agent.answer("Question")

    assert result == {"answer": "Answer", "sources": []}
    call = knowledge_agent.answer.call_args
    assert call.args == ("Question",)
    assert call.kwargs["category"] == category
    assert call.kwargs["instructions"]
