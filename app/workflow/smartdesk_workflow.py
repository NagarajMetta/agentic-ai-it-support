from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from app.agents.ticket_creation_agent import (
    TicketCreationAgent,
    TicketValidationError,
)
from app.services.ticket_request_ledger import (
    TicketRequest,
    TicketRequestLedger,
    TicketRequestNotFoundError,
)
from app.workflow.checkpointing import create_sqlite_checkpointer
from app.workflow.router import route_intent
from app.workflow.state import WorkflowState

if TYPE_CHECKING:
    from app.agents.hr_support_agent import HRSupportAgent
    from app.agents.it_support_agent import ITSupportAgent

logger = logging.getLogger(__name__)

_CLARIFICATION_ANSWER = (
    "I can help with IT support or HR questions. Please clarify whether "
    "your question is about IT (such as a password, VPN, or device) or HR "
    "(such as leave, payroll, or benefits)."
)
_IT_ERROR_ANSWER = (
    "The IT support agent could not complete your request because of a "
    "service error. Please try again later."
)
_HR_ERROR_ANSWER = (
    "The HR support agent could not complete your request because of a "
    "service error. Please try again later."
)
_TICKET_ERROR_ANSWER = (
    "The support ticket could not be created. Please check the details and "
    "try again later."
)
_TICKET_UNCERTAIN_ANSWER = (
    "GitHub did not confirm whether it created the issue. Check the "
    "repository using the request marker before trying again."
)
_TICKET_IN_PROGRESS_ANSWER = (
    "This ticket request is already being processed. No duplicate issue "
    "request was sent."
)
_TICKET_FIELDS = (
    "employee_email",
    "issue_summary",
    "issue_description",
)


def _missing_ticket_fields(state: WorkflowState) -> list[str]:
    return [
        field
        for field in _TICKET_FIELDS
        if not isinstance(state.get(field), str) or not state[field].strip()
    ]


def _confirmation_value(value: Any) -> str:
    if isinstance(value, bool):
        return "approved" if value else "declined"
    if isinstance(value, dict):
        if isinstance(value.get("confirmed"), bool):
            return _confirmation_value(value["confirmed"])
        value = value.get("response", "")
    if not isinstance(value, str):
        return "unclear"

    answer = " ".join(value.casefold().strip().split())
    if answer in {"yes", "y", "approve", "approved", "confirm", "confirmed"}:
        return "approved"
    if answer in {"no", "n", "decline", "declined", "cancel", "cancelled"}:
        return "declined"
    return "unclear"


def _require_thread_id(config: RunnableConfig) -> str:
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id") if configurable else None
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError(
            "A non-empty stable thread_id is required for ticket operations."
        )
    return thread_id.strip()


def _record_result(record: TicketRequest) -> dict[str, Any]:
    issue = None
    if record["status"] == "created":
        issue = {
            "number": record["issue_number"],
            "url": record["issue_url"],
            "title": record["issue_title"],
        }
    return {
        "status": record["status"],
        "success": record["status"] == "created",
        "issue": issue,
        "error": None,
        "ticket_request_id": record["request_id"],
    }


def build_smartdesk_workflow(
    it_agent: ITSupportAgent | None = None,
    hr_agent: HRSupportAgent | None = None,
    ticket_agent: TicketCreationAgent | None = None,
    checkpointer: Any | None = None,
    ticket_ledger: TicketRequestLedger | None = None,
    checkpoint_path: str | Path | None = None,
) -> CompiledStateGraph:
    """Build the support and confirmed ticket-creation workflow.

    The default checkpoint database is file-backed. Ticket operations require
    a stable non-empty ``thread_id``; callers must reuse it when resuming.
    """
    if it_agent is None or hr_agent is None:
        from app.agents.hr_support_agent import HRSupportAgent
        from app.agents.it_support_agent import ITSupportAgent
        from app.agents.rag_knowledge_agent import RAGKnowledgeAgent

        knowledge_agent = RAGKnowledgeAgent()
        if it_agent is None:
            it_agent = ITSupportAgent(knowledge_agent)
        if hr_agent is None:
            hr_agent = HRSupportAgent(knowledge_agent)

    if ticket_agent is None:
        ticket_agent = TicketCreationAgent()

    if checkpointer is None:
        checkpointer = create_sqlite_checkpointer(checkpoint_path)

    assert it_agent is not None
    assert hr_agent is not None

    def get_ledger() -> TicketRequestLedger:
        nonlocal ticket_ledger
        if ticket_ledger is None:
            ticket_ledger = TicketRequestLedger()
        return ticket_ledger

    def route_from_record(record: TicketRequest) -> dict[str, Any]:
        update: dict[str, Any] = {
            "ticket_creation_status": record["status"],
            "ticket_result": _record_result(record),
        }
        return update

    def router_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        intent = route_intent(state.get("question", ""))
        update: dict[str, Any] = {"intent": intent}
        if intent != "ticket":
            return update

        thread_id = _require_thread_id(config)
        request_id = state.get("ticket_request_id") or str(uuid4())
        update.update({
            "ticket_requested": True,
            "ticket_request_id": request_id,
            "ticket_thread_id": thread_id,
        })

        ledger = get_ledger()
        try:
            existing = ledger.get_request(request_id, thread_id)
        except TicketRequestNotFoundError:
            update["ticket_creation_status"] = "collecting"
            update["ticket_result"] = {}
            return update

        update.update(route_from_record(existing))
        return update

    def it_node(state: WorkflowState) -> dict[str, Any]:
        try:
            result = it_agent.answer(state.get("question", ""))
            return {"answer": result["answer"], "sources": result["sources"]}
        except Exception as error:
            logger.error("IT support agent failed (%s).", type(error).__name__)
            return {"answer": _IT_ERROR_ANSWER, "sources": []}

    def hr_node(state: WorkflowState) -> dict[str, Any]:
        try:
            result = hr_agent.answer(state.get("question", ""))
            return {"answer": result["answer"], "sources": result["sources"]}
        except Exception as error:
            logger.error("HR support agent failed (%s).", type(error).__name__)
            return {"answer": _HR_ERROR_ANSWER, "sources": []}

    def clarify_node(state: WorkflowState) -> dict[str, Any]:
        return {"answer": _CLARIFICATION_ANSWER, "sources": []}

    def collect_ticket_info_node(state: WorkflowState) -> dict[str, Any]:
        missing_fields = _missing_ticket_fields(state)
        validation_error = state.get("ticket_validation_error")
        if not missing_fields and not validation_error:
            return {}

        resume_value = interrupt({
            "kind": "ticket_details",
            "ticket_request_id": state.get("ticket_request_id"),
            "missing_fields": missing_fields,
            "validation_error": validation_error,
        })

        if not isinstance(resume_value, dict):
            return {
                "answer": (
                    "Please provide the requested ticket details as named "
                    "fields so I can prepare the issue."
                ),
                "ticket_creation_status": "collecting",
            }

        update: dict[str, Any] = {
            "ticket_validation_error": "",
            "answer": "",
            "ticket_creation_status": "collecting",
        }
        for field in (*_TICKET_FIELDS, "category", "priority"):
            value = resume_value.get(field)
            if isinstance(value, str):
                update[field] = value
        return update

    def prepare_ticket_node(state: WorkflowState) -> dict[str, Any]:
        try:
            prepared_ticket = ticket_agent.prepare_ticket(
                employee_email=state.get("employee_email", ""),
                issue_summary=state.get("issue_summary", ""),
                issue_description=state.get("issue_description", ""),
                category=state.get("category"),
                priority=state.get("priority"),
            )
        except TicketValidationError as error:
            return {
                "ticket_validation_error": str(error),
                "ticket_creation_status": "collecting",
                "answer": str(error),
            }

        request_id = state["ticket_request_id"]
        thread_id = state["ticket_thread_id"]
        record = get_ledger().ensure_request(request_id, thread_id)
        if record["status"] != "awaiting_confirmation":
            return {
                "prepared_ticket": prepared_ticket,
                **route_from_record(record),
            }

        return {
            "prepared_ticket": prepared_ticket,
            "ticket_validation_error": "",
            "ticket_creation_status": "awaiting_confirmation",
            "confirmation_status": "pending",
        }

    def ticket_preview(state: WorkflowState) -> dict[str, str]:
        ticket = state["prepared_ticket"]
        return {
            "title": ticket["title"],
            "body": (
                f"Employee email: {ticket['employee_email']}\n\n"
                f"Issue description:\n{ticket['body']}"
            ),
        }

    def confirmation_node(state: WorkflowState) -> dict[str, Any]:
        response = interrupt({
            "kind": "ticket_confirmation",
            "ticket_request_id": state.get("ticket_request_id"),
            "preview": ticket_preview(state),
            "message": "Create this GitHub issue? Reply yes or no.",
        })
        status = _confirmation_value(response)
        return {
            "confirmation_status": status,
            "ticket_creation_status": "awaiting_confirmation",
        }

    def clarify_confirmation_node(state: WorkflowState) -> dict[str, Any]:
        response = interrupt({
            "kind": "ticket_confirmation",
            "ticket_request_id": state.get("ticket_request_id"),
            "preview": ticket_preview(state),
            "message": "Please answer explicitly yes to create it or no to cancel.",
        })
        status = _confirmation_value(response)
        return {
            "confirmation_status": status,
            "ticket_creation_status": "awaiting_confirmation",
        }

    def cancel_ticket_node(state: WorkflowState) -> dict[str, Any]:
        record = get_ledger().cancel_request(
            state["ticket_request_id"],
            state["ticket_thread_id"],
        )
        if record["status"] == "created":
            return {
                **route_from_record(record),
                "answer": "",
                "sources": [],
            }
        if record["status"] == "creating":
            return {
                "ticket_creation_status": "creating",
                "ticket_result": _record_result(record),
                "answer": _TICKET_IN_PROGRESS_ANSWER,
                "sources": [],
            }
        if record["status"] == "uncertain":
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": _record_result(record),
                "answer": _TICKET_UNCERTAIN_ANSWER,
                "sources": [],
            }
        return {
            "ticket_creation_status": "cancelled",
            "confirmation_status": "declined",
            "ticket_result": _record_result(record),
            "answer": "Ticket cancelled. No GitHub issue was created.",
            "sources": [],
        }

    def create_ticket_node(state: WorkflowState) -> dict[str, Any]:
        if state.get("confirmation_status") != "approved":
            return {
                "ticket_creation_status": "failed",
                "answer": _TICKET_ERROR_ANSWER,
            }

        request_id = state["ticket_request_id"]
        thread_id = state["ticket_thread_id"]
        claim = get_ledger().claim_creation(request_id, thread_id)
        record = claim["request"]
        if not claim["claimed"]:
            if record["status"] == "created":
                return {
                    **route_from_record(record),
                    "answer": "",
                    "sources": [],
                }
            if record["status"] == "uncertain":
                return {
                    "ticket_creation_status": "uncertain",
                    "ticket_result": _record_result(record),
                    "answer": _TICKET_UNCERTAIN_ANSWER,
                    "sources": [],
                }
            if record["status"] == "creating":
                return {
                    "ticket_creation_status": "creating",
                    "ticket_result": _record_result(record),
                    "answer": _TICKET_IN_PROGRESS_ANSWER,
                    "sources": [],
                }
            return {
                "ticket_creation_status": record["status"],
                "ticket_result": _record_result(record),
                "answer": "This ticket request is no longer awaiting approval.",
                "sources": [],
            }

        try:
            result = ticket_agent.create_ticket(
                state["prepared_ticket"],
                confirmed=True,
                request_id=request_id,
            )
        except Exception as error:
            logger.error(
                "Ticket creation agent failed with an uncertain outcome (%s).",
                type(error).__name__,
            )
            result = {
                "status": "uncertain",
                "success": False,
                "issue": None,
                "error": _TICKET_UNCERTAIN_ANSWER,
            }

        result_with_request_id = {
            **result,
            "ticket_request_id": request_id,
        }
        result_status = result.get("status")

        if result_status == "created" and result.get("success"):
            issue = result.get("issue") or {}
            try:
                record = get_ledger().mark_created(
                    request_id,
                    thread_id,
                    issue["number"],
                    issue["url"],
                    issue["title"],
                )
            except Exception as error:
                logger.error(
                    "Could not persist created ticket state (%s).",
                    type(error).__name__,
                )
                try:
                    get_ledger().mark_uncertain(request_id, thread_id)
                except Exception as ledger_error:
                    logger.error(
                        "Could not persist uncertain ticket state (%s).",
                        type(ledger_error).__name__,
                    )
                return {
                    "ticket_creation_status": "uncertain",
                    "ticket_result": {
                        **result_with_request_id,
                        "status": "uncertain",
                        "success": False,
                    },
                    "answer": _TICKET_UNCERTAIN_ANSWER,
                    "sources": [],
                }

            return {
                "ticket_creation_status": "created",
                "ticket_result": {
                    **_record_result(record),
                    "ticket_request_id": request_id,
                },
                "answer": "",
                "sources": [],
            }

        if result_status == "uncertain":
            get_ledger().mark_uncertain(request_id, thread_id)
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": result_with_request_id,
                "answer": _TICKET_UNCERTAIN_ANSWER,
                "sources": [],
            }

        get_ledger().release_creation(request_id, thread_id)
        return {
            "ticket_creation_status": "failed",
            "ticket_result": result_with_request_id,
            "answer": _TICKET_ERROR_ANSWER,
            "sources": [],
        }

    def created_ticket_node(state: WorkflowState) -> dict[str, Any]:
        result = state.get("ticket_result", {})
        issue = result.get("issue") or {}
        return {
            "answer": (
                f"GitHub issue #{issue.get('number')} was created: "
                f"{issue.get('url')}"
            ),
            "sources": [],
        }

    def ticket_error_node(state: WorkflowState) -> dict[str, Any]:
        return {
            "answer": _TICKET_ERROR_ANSWER,
            "sources": [],
        }

    def ticket_uncertain_node(state: WorkflowState) -> dict[str, Any]:
        return {
            "ticket_creation_status": "uncertain",
            "answer": _TICKET_UNCERTAIN_ANSWER,
            "sources": [],
        }

    def ticket_in_progress_node(state: WorkflowState) -> dict[str, Any]:
        return {
            "ticket_creation_status": "creating",
            "answer": _TICKET_IN_PROGRESS_ANSWER,
            "sources": [],
        }

    workflow = StateGraph(WorkflowState)
    workflow.add_node("router", router_node)
    workflow.add_node("it_agent", it_node)
    workflow.add_node("hr_agent", hr_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("collect_ticket_info", collect_ticket_info_node)
    workflow.add_node("prepare_ticket", prepare_ticket_node)
    workflow.add_node("confirm_ticket", confirmation_node)
    workflow.add_node("clarify_confirmation", clarify_confirmation_node)
    workflow.add_node("cancel_ticket", cancel_ticket_node)
    workflow.add_node("create_ticket", create_ticket_node)
    workflow.add_node("ticket_created", created_ticket_node)
    workflow.add_node("ticket_error", ticket_error_node)
    workflow.add_node("ticket_uncertain", ticket_uncertain_node)
    workflow.add_node("ticket_in_progress", ticket_in_progress_node)
    workflow.set_entry_point("router")

    def route_from_router(state: WorkflowState) -> str:
        intent = state.get("intent", "clarify")
        if intent == "ticket":
            status = state.get("ticket_creation_status")
            if status == "created":
                return "ticket_created"
            if status == "uncertain":
                return "ticket_uncertain"
            if status == "creating":
                return "ticket_in_progress"
            if status == "cancelled":
                return "cancel_ticket"
            return "collect_ticket_info"
        return intent

    workflow.add_conditional_edges(
        "router",
        route_from_router,
        {
            "it": "it_agent",
            "hr": "hr_agent",
            "clarify": "clarify",
            "collect_ticket_info": "collect_ticket_info",
            "ticket_created": "ticket_created",
            "ticket_uncertain": "ticket_uncertain",
            "ticket_in_progress": "ticket_in_progress",
            "cancel_ticket": "cancel_ticket",
        },
    )
    workflow.add_conditional_edges(
        "collect_ticket_info",
        lambda state: (
            "collect_ticket_info"
            if _missing_ticket_fields(state)
            or state.get("ticket_validation_error")
            else "prepare_ticket"
        ),
        {
            "collect_ticket_info": "collect_ticket_info",
            "prepare_ticket": "prepare_ticket",
        },
    )

    def route_after_preparation(state: WorkflowState) -> str:
        status = state.get("ticket_creation_status")
        if status == "collecting":
            return "collect_ticket_info"
        if status == "created":
            return "ticket_created"
        if status == "uncertain":
            return "ticket_uncertain"
        if status == "creating":
            return "ticket_in_progress"
        if status == "cancelled":
            return "cancel_ticket"
        return "confirm_ticket"

    workflow.add_conditional_edges(
        "prepare_ticket",
        route_after_preparation,
        {
            "collect_ticket_info": "collect_ticket_info",
            "confirm_ticket": "confirm_ticket",
            "ticket_created": "ticket_created",
            "ticket_uncertain": "ticket_uncertain",
            "ticket_in_progress": "ticket_in_progress",
            "cancel_ticket": "cancel_ticket",
        },
    )

    def route_confirmation(state: WorkflowState) -> str:
        status = state.get("confirmation_status")
        if status == "approved":
            return "create_ticket"
        if status == "declined":
            return "cancel_ticket"
        return "clarify_confirmation"

    confirmation_routes = {
        "create_ticket": "create_ticket",
        "cancel_ticket": "cancel_ticket",
        "clarify_confirmation": "clarify_confirmation",
    }
    workflow.add_conditional_edges(
        "confirm_ticket",
        route_confirmation,
        confirmation_routes,
    )
    workflow.add_conditional_edges(
        "clarify_confirmation",
        route_confirmation,
        confirmation_routes,
    )
    workflow.add_conditional_edges(
        "create_ticket",
        lambda state: state.get("ticket_creation_status", "failed"),
        {
            "created": "ticket_created",
            "uncertain": "ticket_uncertain",
            "creating": "ticket_in_progress",
            "cancelled": "cancel_ticket",
            "failed": "ticket_error",
            "awaiting_confirmation": "ticket_error",
        },
    )

    for node in (
        "it_agent",
        "hr_agent",
        "clarify",
        "cancel_ticket",
        "ticket_created",
        "ticket_error",
        "ticket_uncertain",
        "ticket_in_progress",
    ):
        workflow.add_edge(node, END)

    return workflow.compile(checkpointer=checkpointer)
