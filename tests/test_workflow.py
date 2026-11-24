from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.workflow.router import route_intent
from app.workflow.smartdesk_workflow import build_smartdesk_workflow


@pytest.mark.parametrize(
    "question",
    [
        "How do I reset my password?",
        "My VPN cannot connect.",
        "I need help installing software on my laptop.",
        "The office network is unavailable.",
    ],
)
def test_router_identifies_it_questions(question):
    assert route_intent(question) == "it"


@pytest.mark.parametrize(
    "question",
    [
        "How do I request sick leave?",
        "How many sick leaves are available?",
        "How do I apply for annual leave?",
        "What is the casual leave policy?",
        "Can I request time off?",
        "How many vacation days do I get?",
        "When is payroll processed?",
        "Can I work from home?",
        "What benefits are available?",
    ],
)
def test_router_identifies_hr_questions(question):
    assert route_intent(question) == "hr"


def test_router_clarifies_ambiguous_question():
    assert route_intent("Can you help me with this?") == "clarify"


def test_router_clarifies_mixed_it_and_hr_question():
    assert route_intent("My VPN is down, and I need to check my payroll.") == "clarify"


def test_router_clarifies_out_of_scope_question():
    assert route_intent("What is the weather forecast?") == "clarify"


def test_router_routes_explicit_ticket_request():
    assert route_intent("Please create a support ticket for this issue.") == "ticket"


def test_it_agent_executes_through_graph():
    question = "How do I reset my password?"
    it_agent = Mock()
    it_agent.answer.return_value = {"answer": "Use the reset portal.", "sources": []}
    hr_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=hr_agent,
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": question},
        config={"configurable": {"thread_id": "unit-it-password"}},
    )

    assert result["intent"] == "it"
    assert result["answer"] == "Use the reset portal."
    assert result["sources"] == []
    it_agent.answer.assert_called_once_with(question)
    hr_agent.answer.assert_not_called()


def test_hr_agent_executes_through_graph():
    question = "How do I request annual leave?"
    hr_agent = Mock()
    hr_agent.answer.return_value = {
        "answer": "Submit a request through the HR portal.",
        "sources": [],
    }
    it_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=hr_agent,
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": question},
        config={"configurable": {"thread_id": "unit-hr-leave"}},
    )

    assert result["intent"] == "hr"
    assert result["answer"] == "Submit a request through the HR portal."
    assert result["sources"] == []
    hr_agent.answer.assert_called_once_with(question)
    it_agent.answer.assert_not_called()


def test_clarify_intent_returns_clarification_without_calling_agents():
    it_agent = Mock()
    hr_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=hr_agent,
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": "Can you help me?"},
        config={"configurable": {"thread_id": "unit-clarify"}},
    )

    assert result["intent"] == "clarify"
    assert "Please clarify" in result["answer"]
    assert result["sources"] == []
    it_agent.answer.assert_not_called()
    hr_agent.answer.assert_not_called()


def test_agent_failure_returns_clear_error_without_exposing_exception():
    question = "How do I reset my password?"
    it_agent = Mock()
    it_agent.answer.side_effect = RuntimeError("API key=secret-value")
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": question},
        config={"configurable": {"thread_id": "unit-it-failure"}},
    )

    assert result["intent"] == "it"
    assert "service error" in result["answer"]
    assert "secret-value" not in result["answer"]
    assert result["sources"] == []
