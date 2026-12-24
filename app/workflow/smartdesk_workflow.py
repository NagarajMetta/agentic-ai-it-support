from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from app.agents.ticket_creation_agent import (
    TicketCreationAgent,
    TicketValidationError,
)
from app.services.ticket_request_ledger import (
    TicketRequest,
    TicketRequestConflictError,
    TicketRequestLedger,
    TicketRequestNotFoundError,
)
from app.observability import ObservedWorkflow, get_observability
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
    "The ticket creation outcome is uncertain, so reconciliation is required. "
    "Check the repository for the request marker. Do not retry until you "
    "confirm whether the issue was created."
)
_TICKET_IN_PROGRESS_ANSWER = (
    "This ticket request is marked as being created. No duplicate GitHub "
    "request was sent. If this persists, reconcile it using the request "
    "marker before retrying."
)
_TICKET_RECONCILIATION_NOT_FOUND_ANSWER = (
    "Manual reconciliation is required because no GitHub issue with this "
    "request marker was found. The request remains uncertain; no retry was "
    "attempted. Verify the repository before deciding how to proceed."
)
_TICKET_RECONCILIATION_FAILED_ANSWER = (
    "Reconciliation is required because GitHub could not verify whether this "
    "ticket was created. The request remains uncertain; no retry was attempted. "
    "Check the repository or retry reconciliation later."
)
_TICKET_RECONCILIATION_PERSIST_FAILED_ANSWER = (
    "The matching GitHub issue was found, but its result could not be saved. "
    "The request remains uncertain; no new issue was created."
)
_TICKET_FIELDS = (
    "employee_email",
    "issue_summary",
    "issue_description",
)
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_TICKET_STATUS_AUTH_ERROR = (
    "I could not verify your identity for ticket lookup. Please use an "
    "authorized application or contact support."
)
_TICKET_STATUS_EMAIL_ERROR = (
    "Please provide a valid employee email address to look up tickets."
)
_TICKET_STATUS_LOOKUP_ERROR = (
    "I could not retrieve ticket status right now. Please try again later."
)
_ESCALATION_ACCEPTED_ANSWER = (
    "Escalation accepted. Your unresolved question is marked as handoff-ready "
    "for human support. No ticket has been created."
)
_ESCALATION_DECLINED_ANSWER = (
    "Escalation declined. No support ticket was created."
)
_ESCALATION_REASON_TEXT = {
    "insufficient": "The knowledge evidence was insufficient.",
    "partial": "The knowledge evidence was only partial.",
    "validation_failed": "The generated response could not be validated safely.",
}


def _missing_ticket_fields(state: WorkflowState) -> list[str]:
    return [
        field
        for field in _TICKET_FIELDS
        if not isinstance(state.get(field), str) or not state[field].strip()
    ]


def _is_valid_email(value: Any) -> bool:
    return isinstance(value, str) and bool(_EMAIL_PATTERN.fullmatch(value.strip()))


def _authenticated_email_from_config(config: RunnableConfig) -> str | None:
    configurable = config.get("configurable", {})
    if not isinstance(configurable, dict):
        return None
    email = configurable.get("authenticated_email")
    return email if _is_valid_email(email) else None


def _format_ticket_status(issue: dict[str, Any]) -> str:
    lines = [
        f"Ticket #{issue['number']}: {issue['title']}",
        f"Status: {issue['state'].capitalize()}",
        f"Link: {issue['url']}",
    ]
    if issue.get("created_at"):
        lines.append(f"Created: {issue['created_at']}")
    if issue.get("updated_at"):
        lines.append(f"Last updated: {issue['updated_at']}")
    return "\n".join(lines)


def _requested_issue_state(question: str) -> str | None:
    if re.search(
        r"\b(?:show|list|view|get)\b.{0,30}\bopen\s+"
        r"(?:support\s+)?(?:tickets?|issues?|requests?)\b",
        question,
        re.IGNORECASE,
    ):
        return "open"
    if re.search(
        r"\b(?:show|list|view|get)\b.{0,30}\b"
        r"(?:closed|resolved)\s+(?:support\s+)?"
        r"(?:tickets?|issues?|requests?)\b",
        question,
        re.IGNORECASE,
    ):
        return "closed"
    return None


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


def _escalation_decision_value(value: Any) -> str:
    if isinstance(value, bool):
        return "accepted" if value else "declined"
    if isinstance(value, dict):
        if isinstance(value.get("accepted"), bool):
            return (
                "accepted"
                if value["accepted"]
                else "declined"
            )
        value = value.get("decision", value.get("response", ""))
    if not isinstance(value, str):
        return "unclear"

    answer = " ".join(value.casefold().strip().split())
    if answer in {"yes", "y", "accept", "accepted", "escalate"}:
        return "accepted"
    if answer in {"no", "n", "decline", "declined", "do not escalate"}:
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
) -> ObservedWorkflow:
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

    def recovery_update(
        request_id: str,
        thread_id: str,
        record: TicketRequest,
        config: RunnableConfig,
        employee_email: str | None = None,
    ) -> dict[str, Any]:
        ledger = get_ledger()
        observability = get_observability()
        with observability.bind_from_config(config):
            observability.emit_event(
                "ticket.recovery.started",
                status=record["status"],
                attributes={"request_status": record["status"]},
            )
        if record["status"] == "creating":
            try:
                if not ledger.is_creation_stale(request_id, thread_id):
                    with observability.bind_from_config(config):
                        observability.emit_event(
                            "ticket.recovery.in_progress",
                            status="in_progress",
                            attributes={"request_status": "creating"},
                        )
                    return {
                        "ticket_creation_status": "creating",
                        "ticket_result": _record_result(record),
                    }
                record = ledger.mark_uncertain(request_id, thread_id)
            except Exception as error:
                logger.error(
                    "Could not begin ticket recovery (%s).",
                    type(error).__name__,
                )
                with observability.bind_from_config(config):
                    observability.emit_event(
                        "ticket.recovery.failed",
                        status="failed",
                        error_type=type(error).__name__,
                    )
                return {
                    "ticket_creation_status": "creating",
                    "ticket_result": {
                        **_record_result(record),
                        "error": _TICKET_RECONCILIATION_FAILED_ANSWER,
                    },
                }

        if record["status"] == "created":
            return route_from_record(record)

        try:
            with observability.bind_from_config(config):
                issue = ticket_agent.reconcile_ticket(request_id)
            if issue is not None and (
                not isinstance(issue, dict)
                or not isinstance(issue.get("number"), int)
                or isinstance(issue.get("number"), bool)
                or not isinstance(issue.get("url"), str)
                or not isinstance(issue.get("title"), str)
            ):
                raise ValueError("Invalid issue returned by reconciliation.")
        except Exception as error:
            logger.error(
                "Ticket request reconciliation failed (%s).",
                type(error).__name__,
            )
            with observability.bind_from_config(config):
                observability.emit_event(
                    "ticket.recovery.failed",
                    status="failed",
                    error_type=type(error).__name__,
                )
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    **_record_result(record),
                    "error": _TICKET_RECONCILIATION_FAILED_ANSWER,
                },
            }

        if issue is None:
            with observability.bind_from_config(config):
                observability.emit_event(
                    "ticket.recovery.completed",
                    status="uncertain",
                    attributes={"request_status": "uncertain"},
                )
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    **_record_result(record),
                    "error": _TICKET_RECONCILIATION_NOT_FOUND_ANSWER,
                },
            }

        try:
            record = ledger.mark_created(
                request_id,
                thread_id,
                issue["number"],
                issue["url"],
                issue["title"],
                employee_email,
            )
        except Exception as error:
            logger.error(
                "Could not persist reconciled ticket result (%s).",
                type(error).__name__,
            )
            with observability.bind_from_config(config):
                observability.emit_event(
                    "ticket.recovery.failed",
                    status="failed",
                    error_type=type(error).__name__,
                )
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    **_record_result(record),
                    "error": _TICKET_RECONCILIATION_PERSIST_FAILED_ANSWER,
                },
            }
        with observability.bind_from_config(config):
            observability.emit_event(
                "ticket.recovery.completed",
                status="created",
                attributes={"request_status": "created"},
            )
        return route_from_record(record)

    def router_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        observability = get_observability()
        with observability.bind_from_config(config):
            with observability.span(
                "router.route",
                kind="router",
                thread_id=observability.thread_id_from_config(config),
            ) as route_span:
                intent = route_intent(state.get("question", ""))
                route_span.attributes["intent"] = intent
            observability.emit_event(
                "router.decision",
                thread_id=observability.thread_id_from_config(config),
                status="completed",
                attributes={"intent": intent},
            )
        update: dict[str, Any] = {"intent": intent}
        if intent == "ticket_status":
            _require_thread_id(config)
            update.update({
                "ticket_status_status": "collecting",
                "ticket_status_tickets": [],
                "ticket_status_validation_error": "",
                "ticket_status_selected": {},
            })
            return update
        if intent != "ticket":
            return update

        thread_id = _require_thread_id(config)
        request_id = state.get("ticket_request_id") or str(uuid4())
        update.update({
            "ticket_requested": True,
            "ticket_request_id": request_id,
            "ticket_thread_id": thread_id,
            "answer": "",
            "sources": [],
        })

        ledger = get_ledger()
        checkpoint_status = state.get("ticket_creation_status")
        try:
            existing = ledger.get_request(request_id, thread_id)
        except TicketRequestConflictError as error:
            logger.warning(
                "Ticket request thread ownership check failed (%s).",
                type(error).__name__,
            )
            update.update({
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    "status": "uncertain",
                    "success": False,
                    "issue": None,
                    "error": _TICKET_UNCERTAIN_ANSWER,
                    "ticket_request_id": request_id,
                },
            })
            return update
        except TicketRequestNotFoundError:
            if (
                checkpoint_status is not None
                and checkpoint_status != "collecting"
            ):
                update.update({
                    "ticket_creation_status": "uncertain",
                    "ticket_result": {
                        "status": "uncertain",
                        "success": False,
                        "issue": None,
                        "error": _TICKET_UNCERTAIN_ANSWER,
                        "ticket_request_id": request_id,
                    },
                })
                return update
            update["ticket_creation_status"] = "collecting"
            update["ticket_result"] = {}
            return update

        if (
            existing["status"] == "awaiting_confirmation"
            and checkpoint_status
            in {"creating", "created", "uncertain", "cancelled"}
        ):
            update.update({
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    "status": "uncertain",
                    "success": False,
                    "issue": None,
                    "error": _TICKET_UNCERTAIN_ANSWER,
                    "ticket_request_id": request_id,
                },
            })
            return update

        if existing["status"] in {"creating", "uncertain"}:
            update.update(
                recovery_update(
                    request_id,
                    thread_id,
                    existing,
                    config,
                    state.get("employee_email"),
                )
            )
            return update

        update.update(route_from_record(existing))
        return update

    def it_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        if state.get("escalation_status") in {
            "hand_off_ready",
            "declined",
        }:
            return {
                "sources": state.get("sources", []),
                "knowledge_status": state.get(
                    "knowledge_status",
                    "insufficient",
                ),
            }
        try:
            with get_observability().bind_from_config(config):
                typed_answer = getattr(
                    it_agent,
                    "answer_with_outcome",
                    None,
                )
                outcome = (
                    typed_answer(state.get("question", ""))
                    if callable(typed_answer)
                    else None
                )
                if not isinstance(outcome, dict):
                    result = it_agent.answer(state.get("question", ""))
                    outcome = None
                else:
                    result = {
                        "answer": outcome.get("answer", ""),
                        "sources": outcome.get("sources", []),
                    }
            update: dict[str, Any] = {
                "answer": result["answer"],
                "sources": result["sources"],
            }
            if isinstance(outcome, dict):
                status = outcome.get("status")
                if status in {
                    "answered",
                    "insufficient",
                    "partial",
                    "validation_failed",
                    "retrieval_failed",
                    "llm_failed",
                }:
                    update["knowledge_status"] = status
            return update
        except Exception as error:
            logger.error("IT support agent failed (%s).", type(error).__name__)
            return {"answer": _IT_ERROR_ANSWER, "sources": []}

    def hr_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        if state.get("escalation_status") in {
            "hand_off_ready",
            "declined",
        }:
            return {
                "sources": state.get("sources", []),
                "knowledge_status": state.get(
                    "knowledge_status",
                    "insufficient",
                ),
            }
        try:
            with get_observability().bind_from_config(config):
                typed_answer = getattr(
                    hr_agent,
                    "answer_with_outcome",
                    None,
                )
                outcome = (
                    typed_answer(state.get("question", ""))
                    if callable(typed_answer)
                    else None
                )
                if not isinstance(outcome, dict):
                    result = hr_agent.answer(state.get("question", ""))
                    outcome = None
                else:
                    result = {
                        "answer": outcome.get("answer", ""),
                        "sources": outcome.get("sources", []),
                    }
            update = {
                "answer": result["answer"],
                "sources": result["sources"],
            }
            if isinstance(outcome, dict):
                status = outcome.get("status")
                if status in {
                    "answered",
                    "insufficient",
                    "partial",
                    "validation_failed",
                    "retrieval_failed",
                    "llm_failed",
                }:
                    update["knowledge_status"] = status
            return update
        except Exception as error:
            logger.error("HR support agent failed (%s).", type(error).__name__)
            return {"answer": _HR_ERROR_ANSWER, "sources": []}

    def clarify_node(state: WorkflowState) -> dict[str, Any]:
        return {
            "answer": _CLARIFICATION_ANSWER,
            "sources": [],
            "knowledge_status": "insufficient",
            "escalation_status": "not_offered",
            "escalation_decision": "pending",
            "escalation_reason": "",
            "escalation_thread_id": "",
        }

    def escalation_offer_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        if state.get("escalation_status") in {
            "hand_off_ready",
            "declined",
        }:
            if state.get("escalation_status") == "declined":
                return {
                    "escalation_decision": "declined",
                    "answer": _ESCALATION_DECLINED_ANSWER,
                }
            return {
                "escalation_decision": "accepted",
                "escalation_status": "hand_off_ready",
                "answer": _ESCALATION_ACCEPTED_ANSWER,
            }
        status = state.get("knowledge_status")
        reason = _ESCALATION_REASON_TEXT.get(status, "")
        thread_id = _require_thread_id(config)
        answer = state.get("answer", "")
        return {
            "answer": (
                f"{answer}\n\n"
                "Would you like to escalate this unresolved question to "
                "human support? Reply yes or no."
            ),
            "escalation_status": "offered",
            "escalation_decision": "pending",
            "escalation_reason": reason,
            "escalation_thread_id": thread_id,
        }

    def escalation_decision_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        current_status = state.get("escalation_status")
        if current_status == "declined":
            return {
                "escalation_decision": "declined",
                "answer": _ESCALATION_DECLINED_ANSWER,
            }
        if current_status in {"accepted", "hand_off_ready"}:
            return {
                "escalation_decision": "accepted",
                "escalation_status": "hand_off_ready",
                "answer": _ESCALATION_ACCEPTED_ANSWER,
            }

        response = interrupt({
            "kind": "escalation_decision",
            "message": (
                "Would you like to escalate this unresolved question "
                "to human support? Reply yes or no."
            ),
            "reason": state.get("escalation_reason", ""),
            "thread_id": state.get(
                "escalation_thread_id",
                _require_thread_id(config),
            ),
        })
        decision = _escalation_decision_value(response)
        if decision == "accepted":
            return {
                "escalation_status": "hand_off_ready",
                "escalation_decision": "accepted",
                "answer": _ESCALATION_ACCEPTED_ANSWER,
            }
        if decision == "declined":
            return {
                "escalation_status": "declined",
                "escalation_decision": "declined",
                "answer": _ESCALATION_DECLINED_ANSWER,
            }
        return {
            "escalation_status": "offered",
            "escalation_decision": "unclear",
            "answer": (
                "Please answer explicitly yes to escalate or no to decline. "
                "No ticket has been created."
            ),
        }

    def collect_ticket_status_email_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        _require_thread_id(config)
        authenticated_email = _authenticated_email_from_config(config)
        if not _is_valid_email(authenticated_email):
            return {
                "ticket_status_status": "unauthorized",
                "answer": _TICKET_STATUS_AUTH_ERROR,
                "sources": [],
            }

        employee_email = state.get("employee_email", "")
        validation_error = state.get("ticket_status_validation_error", "")
        if not _is_valid_email(employee_email) or validation_error:
            resume_value = interrupt({
                "kind": "ticket_status_email",
                "message": "Enter your employee email to look up your tickets.",
                "validation_error": validation_error,
            })
            if isinstance(resume_value, dict):
                employee_email = resume_value.get(
                    "employee_email",
                    resume_value.get("email", ""),
                )
            elif isinstance(resume_value, str):
                employee_email = resume_value

        if not _is_valid_email(employee_email):
            return {
                "employee_email": (
                    employee_email if isinstance(employee_email, str) else ""
                ),
                "ticket_status_status": "collecting",
                "ticket_status_validation_error": _TICKET_STATUS_EMAIL_ERROR,
            }

        normalized_email = employee_email.strip().casefold()
        if normalized_email != authenticated_email.strip().casefold():
            return {
                "ticket_status_status": "unauthorized",
                "answer": _TICKET_STATUS_AUTH_ERROR,
                "sources": [],
            }
        return {
            "employee_email": normalized_email,
            "ticket_status_status": "ready",
            "ticket_status_validation_error": "",
        }

    def lookup_ticket_status_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        observability = get_observability()
        with observability.bind_from_config(config):
            observability.emit_event(
                "ticket.status_lookup.started",
                status="started",
            )
            try:
                records = get_ledger().list_created_for_employee(
                    state.get("employee_email", "")
                )
                tickets: list[dict[str, Any]] = []
                with observability.span(
                    "ticket.status_lookup",
                    kind="internal",
                ):
                    for record in records:
                        issue_number = record["issue_number"]
                        if issue_number is None:
                            raise ValueError("Created ticket has no issue number.")
                        issue = ticket_agent.get_ticket_status(issue_number)
                        if (
                            not isinstance(issue, dict)
                            or issue.get("number") != issue_number
                            or not isinstance(issue.get("title"), str)
                            or not isinstance(issue.get("state"), str)
                            or issue.get("state") not in {"open", "closed"}
                            or not isinstance(issue.get("url"), str)
                        ):
                            raise ValueError("GitHub returned invalid ticket data.")
                        tickets.append(issue)
            except Exception as error:
                logger.error(
                    "Ticket status lookup failed (%s).",
                    type(error).__name__,
                )
                observability.emit_event(
                    "ticket.status_lookup.failed",
                    status="failed",
                    error_type=type(error).__name__,
                )
                return {
                    "ticket_status_status": "failed",
                    "answer": _TICKET_STATUS_LOOKUP_ERROR,
                    "sources": [],
                    "ticket_status_tickets": [],
                }

            if not tickets:
                observability.emit_event(
                    "ticket.status_lookup.completed",
                    status="completed",
                    attributes={"request_status": "not_found"},
                )
                return {
                    "ticket_status_status": "completed",
                    "ticket_status_tickets": [],
                    "answer": (
                        "I could not find any tickets associated with your account."
                    ),
                    "sources": [],
                }

            requested_state = _requested_issue_state(
                state.get("question", "")
            )
            if requested_state is not None:
                tickets = [
                    ticket
                    for ticket in tickets
                    if ticket["state"] == requested_state
                ]
                if not tickets:
                    state_label = "open" if requested_state == "open" else "closed"
                    observability.emit_event(
                        "ticket.status_lookup.completed",
                        status="completed",
                        attributes={"request_status": "not_found"},
                    )
                    return {
                        "ticket_status_status": "completed",
                        "ticket_status_tickets": [],
                        "answer": (
                            f"No {state_label} tickets were found for your account."
                        ),
                        "sources": [],
                    }

            if len(tickets) == 1:
                observability.emit_event(
                    "ticket.status_lookup.completed",
                    status="completed",
                    attributes={"request_status": "found"},
                )
                return {
                    "ticket_status_status": "completed",
                    "ticket_status_tickets": tickets,
                    "answer": _format_ticket_status(tickets[0]),
                    "sources": [],
                }

            observability.emit_event(
                "ticket.status_lookup.completed",
                status="completed",
                attributes={"request_status": "found"},
            )
            return {
                "ticket_status_status": "selecting",
                "ticket_status_tickets": tickets,
                "ticket_status_validation_error": "",
                "answer": "",
                "sources": [],
            }

    def select_ticket_status_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        tickets = state.get("ticket_status_tickets", [])
        if not tickets:
            return {
                "ticket_status_status": "failed",
                "answer": _TICKET_STATUS_LOOKUP_ERROR,
                "sources": [],
            }

        options = [
            {
                "choice": index,
                "number": issue["number"],
                "title": issue["title"],
                "state": issue["state"],
            }
            for index, issue in enumerate(tickets, start=1)
        ]
        selection = interrupt({
            "kind": "ticket_status_selection",
            "message": "Select a ticket by entering its list number.",
            "validation_error": state.get("ticket_status_validation_error", ""),
            "tickets": options,
        })
        if isinstance(selection, dict):
            selection = selection.get("selection", selection.get("response"))
        try:
            selected_index = int(selection)
        except (TypeError, ValueError):
            selected_index = 0

        if not 1 <= selected_index <= len(tickets):
            return {
                "ticket_status_status": "selecting",
                "ticket_status_validation_error": (
                    f"Choose a number from 1 to {len(tickets)}."
                ),
            }

        selected_ticket = tickets[selected_index - 1]
        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.status_lookup.selected",
                status="completed",
                attributes={"request_status": "selected"},
            )
        return {
            "ticket_status_status": "completed",
            "ticket_status_selected": selected_ticket,
            "ticket_status_validation_error": "",
            "answer": _format_ticket_status(selected_ticket),
            "sources": [],
        }

    def ticket_status_error_node(state: WorkflowState) -> dict[str, Any]:
        return {
            "answer": state.get("answer") or _TICKET_STATUS_LOOKUP_ERROR,
            "sources": [],
        }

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

    def prepare_ticket_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        try:
            with get_observability().bind_from_config(config):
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

        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.approval.requested",
                status="awaiting_confirmation",
                attributes={"approval_status": "pending"},
            )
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

    def confirmation_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        response = interrupt({
            "kind": "ticket_confirmation",
            "ticket_request_id": state.get("ticket_request_id"),
            "preview": ticket_preview(state),
            "message": "Create this GitHub issue? Reply yes or no.",
        })
        status = _confirmation_value(response)
        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.approval.decision",
                status=status,
                attributes={"approval_status": status},
            )
        return {
            "confirmation_status": status,
            "ticket_creation_status": "awaiting_confirmation",
        }

    def clarify_confirmation_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        response = interrupt({
            "kind": "ticket_confirmation",
            "ticket_request_id": state.get("ticket_request_id"),
            "preview": ticket_preview(state),
            "message": "Please answer explicitly yes to create it or no to cancel.",
        })
        status = _confirmation_value(response)
        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.approval.decision",
                status=status,
                attributes={"approval_status": status},
            )
        return {
            "confirmation_status": status,
            "ticket_creation_status": "awaiting_confirmation",
        }

    def cancel_ticket_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        record = get_ledger().cancel_request(
            state["ticket_request_id"],
            state["ticket_thread_id"],
        )
        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.approval.cancelled",
                status=record["status"],
                attributes={"approval_status": "declined"},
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

    def create_ticket_node(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        if state.get("confirmation_status") != "approved":
            return {
                "ticket_creation_status": "failed",
                "answer": _TICKET_ERROR_ANSWER,
            }

        request_id = state["ticket_request_id"]
        thread_id = state["ticket_thread_id"]
        try:
            claim = get_ledger().claim_creation(request_id, thread_id)
        except (TicketRequestConflictError, TicketRequestNotFoundError) as error:
            logger.error(
                "Ticket request could not be claimed (%s).",
                type(error).__name__,
            )
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    "status": "uncertain",
                    "success": False,
                    "issue": None,
                    "error": _TICKET_UNCERTAIN_ANSWER,
                    "ticket_request_id": request_id,
                },
                "answer": _TICKET_UNCERTAIN_ANSWER,
                "sources": [],
            }
        record = claim["request"]
        if not claim["claimed"]:
            if record["status"] == "created":
                return {
                    **route_from_record(record),
                    "answer": "",
                    "sources": [],
                }
            if record["status"] in {"creating", "uncertain"}:
                return recovery_update(
                    request_id,
                    thread_id,
                    record,
                    config,
                    state.get("employee_email"),
                )
            return {
                "ticket_creation_status": record["status"],
                "ticket_result": _record_result(record),
                "answer": "This ticket request is no longer awaiting approval.",
                "sources": [],
            }

        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.creation.claimed",
                status="creating",
                attributes={"request_status": "creating"},
            )
        try:
            with get_observability().bind_from_config(config):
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
                    state.get("employee_email"),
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
                with get_observability().bind_from_config(config):
                    get_observability().emit_event(
                        "ticket.creation.persistence_failed",
                        status="uncertain",
                        error_type=type(error).__name__,
                        attributes={"request_status": "uncertain"},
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

            with get_observability().bind_from_config(config):
                get_observability().emit_event(
                    "ticket.creation.completed",
                    status="created",
                    attributes={"request_status": "created"},
                )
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
            with get_observability().bind_from_config(config):
                get_observability().emit_event(
                    "ticket.creation.uncertain",
                    status="uncertain",
                    attributes={"request_status": "uncertain"},
                )
            return {
                "ticket_creation_status": "uncertain",
                "ticket_result": {
                    **result_with_request_id,
                    "error": _TICKET_UNCERTAIN_ANSWER,
                },
                "answer": _TICKET_UNCERTAIN_ANSWER,
                "sources": [],
            }

        get_ledger().release_creation(request_id, thread_id)
        with get_observability().bind_from_config(config):
            get_observability().emit_event(
                "ticket.creation.failed",
                status="failed",
                attributes={"request_status": "failed"},
            )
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
        result = state.get("ticket_result", {})
        recovery_message = result.get("error")
        return {
            "ticket_creation_status": "uncertain",
            "answer": (
                recovery_message
                if isinstance(recovery_message, str) and recovery_message
                else _TICKET_UNCERTAIN_ANSWER
            ),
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
    workflow.add_node("escalation_offer", escalation_offer_node)
    workflow.add_node("escalation_decision", escalation_decision_node)
    workflow.add_node(
        "collect_ticket_status_email",
        collect_ticket_status_email_node,
    )
    workflow.add_node("lookup_ticket_status", lookup_ticket_status_node)
    workflow.add_node("select_ticket_status", select_ticket_status_node)
    workflow.add_node("ticket_status_error", ticket_status_error_node)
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
        if intent == "ticket_status":
            if state.get("ticket_status_status") == "unauthorized":
                return "ticket_status_error"
            return "collect_ticket_status_email"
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
            "collect_ticket_status_email": "collect_ticket_status_email",
            "ticket_status_error": "ticket_status_error",
            "collect_ticket_info": "collect_ticket_info",
            "ticket_created": "ticket_created",
            "ticket_uncertain": "ticket_uncertain",
            "ticket_in_progress": "ticket_in_progress",
            "cancel_ticket": "cancel_ticket",
        },
    )
    def route_after_knowledge(state: WorkflowState) -> str:
        if state.get("escalation_status") in {
            "hand_off_ready",
            "declined",
        }:
            return "finish"
        status = state.get("knowledge_status")
        if status in {"insufficient", "partial", "validation_failed"}:
            return "escalation_offer"
        return "finish"

    knowledge_routes = {
        "escalation_offer": "escalation_offer",
        "finish": END,
    }
    workflow.add_conditional_edges(
        "it_agent",
        route_after_knowledge,
        knowledge_routes,
    )
    workflow.add_conditional_edges(
        "hr_agent",
        route_after_knowledge,
        knowledge_routes,
    )
    workflow.add_edge("escalation_offer", "escalation_decision")
    workflow.add_conditional_edges(
        "escalation_decision",
        lambda state: (
            "escalation_decision"
            if state.get("escalation_decision") == "unclear"
            else "finish"
        ),
        {
            "escalation_decision": "escalation_decision",
            "finish": END,
        },
    )
    workflow.add_conditional_edges(
        "collect_ticket_status_email",
        lambda state: (
            "collect_ticket_status_email"
            if state.get("ticket_status_status") == "collecting"
            else (
                "lookup_ticket_status"
                if state.get("ticket_status_status") == "ready"
                else "ticket_status_error"
            )
        ),
        {
            "collect_ticket_status_email": "collect_ticket_status_email",
            "lookup_ticket_status": "lookup_ticket_status",
            "ticket_status_error": "ticket_status_error",
        },
    )
    workflow.add_conditional_edges(
        "lookup_ticket_status",
        lambda state: (
            "select_ticket_status"
            if state.get("ticket_status_status") == "selecting"
            else "finish"
        ),
        {
            "select_ticket_status": "select_ticket_status",
            "finish": END,
        },
    )
    workflow.add_conditional_edges(
        "select_ticket_status",
        lambda state: (
            "select_ticket_status"
            if state.get("ticket_status_status") == "selecting"
            else "finish"
        ),
        {
            "select_ticket_status": "select_ticket_status",
            "finish": END,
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
        "clarify",
        "ticket_status_error",
        "cancel_ticket",
        "ticket_created",
        "ticket_error",
        "ticket_uncertain",
        "ticket_in_progress",
    ):
        workflow.add_edge(node, END)

    return ObservedWorkflow(
        workflow.compile(checkpointer=checkpointer),
        get_observability(),
    )
