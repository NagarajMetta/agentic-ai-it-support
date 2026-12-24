import json
import logging
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents.it_support_agent import ITSupportAgent
from app.agents.rag_knowledge_agent import RAGKnowledgeAgent
from app.agents.ticket_creation_agent import TicketCreationAgent
from app.observability import Observability, ObservedWorkflow, get_observability
from app.services.github_issues_service import GitHubIssuesServiceError
from app.workflow.smartdesk_workflow import build_smartdesk_workflow


def test_structured_logs_include_safe_fields_only(caplog):
    observability = Observability()
    with caplog.at_level(logging.INFO, logger="smartdesk.observability"):
        with observability.span(
            "workflow.execute",
            kind="workflow",
            thread_id="thread-safe",
        ):
            observability.emit_event(
                "router.decision",
                status="completed",
                attributes={
                    "intent": "it",
                    "question": "private employee question",
                },
            )

    log_entry = next(
        entry for entry in caplog.records
        if getattr(entry, "event_name", None) == "router.decision"
    )
    event = json.loads(log_entry.getMessage())
    assert event["thread_id"] == "thread-safe"
    assert event["attributes"] == {"intent": "it"}
    assert "private employee question" not in log_entry.getMessage()


def test_workflow_traces_are_separated_by_thread_id():
    observability = Observability()

    class FakeWorkflow:
        def invoke(self, value, config=None, **kwargs):
            return {"answer": value}

    workflow = ObservedWorkflow(FakeWorkflow(), observability)
    workflow.invoke("first", {"configurable": {"thread_id": "thread-1"}})
    workflow.invoke("second", {"configurable": {"thread_id": "thread-2"}})

    first = observability.get_traces("thread-1")
    second = observability.get_traces("thread-2")
    assert len(first) == len(second) == 1
    assert first[0]["trace_id"] != second[0]["trace_id"]


def test_actual_graph_records_router_and_agent_spans():
    observability = get_observability()
    observability.clear()
    knowledge_agent = Mock()
    knowledge_agent.answer.return_value = {
        "answer": "Use the password reset page.",
        "sources": [],
    }
    workflow = build_smartdesk_workflow(
        it_agent=ITSupportAgent(knowledge_agent),
        hr_agent=Mock(),
        checkpointer=MemorySaver(),
    )

    workflow.invoke(
        {"question": "How do I reset my password?"},
        {"configurable": {"thread_id": "thread-graph-observation"}},
    )

    trace = observability.get_traces("thread-graph-observation")[0]
    span_names = {span["name"] for span in trace["spans"]}
    assert trace["status"] == "success"
    assert {"workflow.execute", "router.route", "agent.answer"} <= span_names


def test_swallowed_agent_exception_marks_workflow_failed():
    observability = Observability()

    class FakeWorkflow:
        def invoke(self, value, config=None, **kwargs):
            with observability.bind_from_config(config):
                try:
                    with observability.span(
                        "agent.answer",
                        kind="agent",
                        agent_name="FakeAgent",
                    ):
                        raise RuntimeError("private failure detail")
                except RuntimeError:
                    return {"answer": "safe failure"}

    workflow = ObservedWorkflow(FakeWorkflow(), observability)
    workflow.invoke(
        {},
        {"configurable": {"thread_id": "thread-failure"}},
    )

    trace = observability.get_traces("thread-failure")[0]
    assert trace["status"] == "failed"
    assert any(span["status"] == "failed" for span in trace["spans"])
    assert observability.get_metrics()["workflow_failed_total"] == 1


def test_stream_close_is_recorded_as_cancelled():
    observability = Observability()

    class FakeWorkflow:
        def stream(self, value, config=None, **kwargs):
            yield {"step": "started"}
            yield {"step": "continued"}

    workflow = ObservedWorkflow(FakeWorkflow(), observability)
    stream = workflow.stream(
        {},
        {"configurable": {"thread_id": "thread-stream"}},
    )
    next(stream)
    stream.close()

    trace = observability.get_traces("thread-stream")[0]
    assert trace["status"] == "cancelled"
    assert observability.get_metrics()["workflow_cancelled_total"] == 1


def test_rag_agent_records_retrieval_and_llm_spans_without_prompt(caplog):
    observability = get_observability()
    observability.clear()
    private_question = "password-reset-secret"

    class Retrieval:
        def search(self, question, category=None):
            return [{
                "id": "password-reset",
                "text": "Use the password reset page.",
                "metadata": {"category": category, "source": "it/password.md"},
                "similarity": 0.82,
            }]

    class LLM:
        def generate_response(self, prompt, response_format=None):
            assert private_question in prompt
            return json.dumps({
                "answer": "Use the password reset page.",
                "evidence_status": "SUFFICIENT",
                "cited_source_ids": ["password-reset"],
                "is_abstention": False,
                "reason": None,
            })

    with caplog.at_level(logging.INFO, logger="smartdesk.observability"):
        agent = RAGKnowledgeAgent(Retrieval(), LLM())
        result = agent.answer(private_question, category="it")

    assert result["answer"] == "Use the password reset page."
    trace = observability.get_traces()[-1]
    span_names = {span["name"] for span in trace["spans"]}
    assert {"agent.answer", "retrieval.search", "llm.generate_response"} <= span_names
    assert observability.get_metrics()["rag_retrievals_total"] == 1
    assert observability.get_metrics()["llm_calls_total"] == 1
    assert private_question not in caplog.text


def test_ticket_tool_failure_is_logged_without_error_message(caplog):
    observability = get_observability()
    observability.clear()

    class GitHub:
        def create_issue(self, **kwargs):
            raise GitHubIssuesServiceError("secret-token-and-private-body")

    ticket_agent = TicketCreationAgent(GitHub())
    ticket = ticket_agent.prepare_ticket(
        employee_email="employee@example.com",
        issue_summary="Laptop problem",
        issue_description="The laptop will not start.",
    )
    with caplog.at_level(logging.INFO, logger="smartdesk.observability"):
        result = ticket_agent.create_ticket(ticket, confirmed=True)

    assert result["status"] == "failed"
    assert observability.get_metrics()["tool_calls_total"] == 1
    assert observability.get_metrics()["tool_call_failures_total"] == 1
    assert "secret-token-and-private-body" not in caplog.text


def test_span_failure_logs_only_error_type(caplog):
    observability = Observability()
    with caplog.at_level(logging.INFO, logger="smartdesk.observability"):
        with pytest.raises(RuntimeError):
            with observability.span("agent.answer", kind="agent"):
                raise RuntimeError("api-key=do-not-log")

    assert "RuntimeError" in caplog.text
    assert "api-key=do-not-log" not in caplog.text
