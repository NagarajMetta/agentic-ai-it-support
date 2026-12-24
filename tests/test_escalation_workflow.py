from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.workflow.checkpointing import create_sqlite_checkpointer
from app.workflow.smartdesk_workflow import build_smartdesk_workflow


def graph_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def interrupt_value(result):
    interrupts = result.get("__interrupt__", ())
    assert interrupts
    return interrupts[0].value


def knowledge_outcome(status):
    answers = {
        "insufficient": "I could not find sufficiently relevant information.",
        "partial": "The retrieved information only partially addresses your question.",
        "validation_failed": "I could not safely validate a response.",
        "answered": "Use the reset portal.",
        "retrieval_failed": "Knowledge retrieval is temporarily unavailable.",
        "llm_failed": "Knowledge response generation is temporarily unavailable.",
    }
    return {
        "status": status,
        "answer": answers[status],
        "sources": [],
    }


@pytest.mark.parametrize(
    "status",
    ["insufficient", "partial", "validation_failed"],
)
def test_unresolved_knowledge_offers_escalation(status):
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome(status)
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(f"offer-{status}"),
    )

    offer = interrupt_value(result)
    assert offer["kind"] == "escalation_decision"
    assert result["knowledge_status"] == status
    assert result["escalation_status"] == "offered"
    assert result["escalation_decision"] == "pending"
    assert result["escalation_reason"]
    assert result["escalation_thread_id"] == f"offer-{status}"
    assert "human support" in offer["message"].lower()


@pytest.mark.parametrize(
    ("resume_value", "expected_status", "expected_decision", "expected_answer"),
    [
        ("yes", "hand_off_ready", "accepted", "handoff-ready"),
        ("no", "declined", "declined", "no support ticket"),
    ],
)
def test_escalation_accept_and_decline_resume_without_creating_ticket(
    resume_value,
    expected_status,
    expected_decision,
    expected_answer,
):
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("insufficient")
    ticket_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=MemorySaver(),
    )
    thread_id = f"escalation-{resume_value}"

    paused = workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(thread_id),
    )
    assert interrupt_value(paused)["kind"] == "escalation_decision"

    resumed = workflow.invoke(
        Command(resume=resume_value),
        config=graph_config(thread_id),
    )

    assert resumed["escalation_status"] == expected_status
    assert resumed["escalation_decision"] == expected_decision
    assert expected_answer in resumed["answer"].lower()
    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()


def test_declined_escalation_is_persisted():
    hr_agent = Mock()
    hr_agent.answer_with_outcome.return_value = knowledge_outcome("partial")
    workflow = build_smartdesk_workflow(
        it_agent=Mock(),
        hr_agent=hr_agent,
        checkpointer=MemorySaver(),
    )

    paused = workflow.invoke(
        {"question": "How much sick leave is available?"},
        config=graph_config("persisted-decline"),
    )
    assert paused["intent"] == "hr"
    assert paused["escalation_status"] == "offered"

    resumed = workflow.invoke(
        Command(resume={"decision": "no"}),
        config=graph_config("persisted-decline"),
    )
    assert resumed["escalation_status"] == "declined"
    assert resumed["escalation_decision"] == "declined"


def test_unclear_escalation_response_requests_explicit_decision_again():
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome(
        "validation_failed"
    )
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        checkpointer=MemorySaver(),
    )

    paused = workflow.invoke(
        {"question": "My laptop cannot connect."},
        config=graph_config("unclear-escalation"),
    )
    unclear = workflow.invoke(
        Command(resume="maybe"),
        config=graph_config("unclear-escalation"),
    )

    assert unclear["escalation_status"] == "offered"
    assert unclear["escalation_decision"] == "unclear"
    assert interrupt_value(unclear)["kind"] == "escalation_decision"
    assert "explicitly yes" in unclear["answer"].lower()


@pytest.mark.parametrize(
    "status",
    ["answered", "retrieval_failed", "llm_failed"],
)
def test_technical_or_answered_outcomes_do_not_offer_escalation(status):
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome(status)
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        checkpointer=MemorySaver(),
    )

    result = workflow.invoke(
        {"question": "How do I reset my password?"},
        config=graph_config(f"no-offer-{status}"),
    )

    assert "__interrupt__" not in result
    assert result.get("knowledge_status") == status
    assert "escalation_status" not in result


def test_it_and_hr_routing_regressions_with_typed_outcomes():
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("answered")
    hr_agent = Mock()
    hr_agent.answer_with_outcome.return_value = knowledge_outcome("answered")
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=hr_agent,
        checkpointer=MemorySaver(),
    )

    it_result = workflow.invoke(
        {"question": "How do I reset my password?"},
        config=graph_config("routing-it"),
    )
    hr_result = workflow.invoke(
        {"question": "How do I request annual leave?"},
        config=graph_config("routing-hr"),
    )

    assert it_result["intent"] == "it"
    assert hr_result["intent"] == "hr"
    it_agent.answer_with_outcome.assert_called_once()
    hr_agent.answer_with_outcome.assert_called_once()


@pytest.mark.parametrize(
    ("resume_value", "expected_status", "expected_decision"),
    [
        ("yes", "hand_off_ready", "accepted"),
        ("no", "declined", "declined"),
    ],
)
def test_sqlite_restart_restores_and_continues_escalation(
    tmp_path,
    resume_value,
    expected_status,
    expected_decision,
):
    checkpoint_path = tmp_path / "escalation-checkpoints.sqlite3"
    thread_id = f"sqlite-escalation-{resume_value}"
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("insufficient")
    ticket_agent = Mock()

    first_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        first_workflow = build_smartdesk_workflow(
            it_agent=it_agent,
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=first_saver,
        )
        paused = first_workflow.invoke(
            {"question": "My VPN is not connecting."},
            config=graph_config(thread_id),
        )
        assert interrupt_value(paused)["kind"] == "escalation_decision"
        assert paused["escalation_status"] == "offered"
        assert paused["escalation_thread_id"] == thread_id
    finally:
        first_saver.close()

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        restarted_workflow = build_smartdesk_workflow(
            it_agent=it_agent,
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=second_saver,
        )
        resumed = restarted_workflow.invoke(
            Command(resume=resume_value),
            config=graph_config(thread_id),
        )
    finally:
        second_saver.close()

    assert resumed["escalation_status"] == expected_status
    assert resumed["escalation_decision"] == expected_decision
    assert resumed["escalation_thread_id"] == thread_id
    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()


def test_original_thread_resumes_but_wrong_thread_does_not_accept(tmp_path):
    checkpoint_path = tmp_path / "escalation-ownership.sqlite3"
    original_thread = "escalation-owner"
    wrong_thread = "escalation-other"
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("insufficient")
    ticket_agent = Mock()

    saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        workflow = build_smartdesk_workflow(
            it_agent=it_agent,
            hr_agent=Mock(),
            ticket_agent=ticket_agent,
            checkpointer=saver,
        )
        paused = workflow.invoke(
            {"question": "My VPN is not connecting."},
            config=graph_config(original_thread),
        )
        assert paused["escalation_thread_id"] == original_thread

        wrong_result = workflow.invoke(
            Command(resume="yes"),
            config=graph_config(wrong_thread),
        )
        assert wrong_result.get("escalation_decision") not in {
            "accepted",
            "hand_off_ready",
        }

        resumed = workflow.invoke(
            Command(resume="yes"),
            config=graph_config(original_thread),
        )
    finally:
        saver.close()

    assert resumed["escalation_status"] == "hand_off_ready"
    assert resumed["escalation_decision"] == "accepted"
    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()


@pytest.mark.parametrize("decision", ["yes", "no"])
def test_completed_escalation_is_not_replayed_as_ticket_action(decision):
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("insufficient")
    ticket_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=MemorySaver(),
    )
    thread_id = f"completed-escalation-{decision}"

    paused = workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(thread_id),
    )
    assert interrupt_value(paused)["kind"] == "escalation_decision"

    completed = workflow.invoke(
        Command(resume=decision),
        config=graph_config(thread_id),
    )
    expected_status = (
        "hand_off_ready" if decision == "yes" else "declined"
    )
    assert completed["escalation_status"] == expected_status
    assert completed["escalation_decision"] == (
        "accepted" if decision == "yes" else "declined"
    )

    replay = workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(thread_id),
    )
    assert replay["escalation_status"] == expected_status
    assert replay["escalation_decision"] == (
        "accepted" if decision == "yes" else "declined"
    )
    assert "__interrupt__" not in replay
    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()


def test_repeated_accept_and_decline_responses_do_not_create_tickets():
    it_agent = Mock()
    it_agent.answer_with_outcome.return_value = knowledge_outcome("insufficient")
    ticket_agent = Mock()
    workflow = build_smartdesk_workflow(
        it_agent=it_agent,
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=MemorySaver(),
    )

    accepted_thread = "repeated-escalation-accept"
    workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(accepted_thread),
    )
    accepted = workflow.invoke(
        Command(resume="yes"),
        config=graph_config(accepted_thread),
    )
    assert accepted["escalation_status"] == "hand_off_ready"

    declined_thread = "repeated-escalation-decline"
    workflow.invoke(
        {"question": "My VPN is not connecting."},
        config=graph_config(declined_thread),
    )
    declined = workflow.invoke(
        Command(resume="no"),
        config=graph_config(declined_thread),
    )
    assert declined["escalation_status"] == "declined"

    ticket_agent.prepare_ticket.assert_not_called()
    ticket_agent.create_ticket.assert_not_called()
