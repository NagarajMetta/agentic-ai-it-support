from typing import Any, Literal, TypedDict

Intent = Literal["it", "hr", "ticket", "clarify"]
TicketCreationStatus = Literal[
    "collecting",
    "awaiting_confirmation",
    "creating",
    "created",
    "cancelled",
    "failed",
    "uncertain",
]
ConfirmationStatus = Literal["pending", "approved", "declined", "unclear"]


class WorkflowState(TypedDict, total=False):
    question: str
    intent: Intent
    answer: str
    sources: list[dict[str, Any]]
    ticket_requested: bool
    employee_email: str
    issue_summary: str
    issue_description: str
    category: str | None
    priority: str | None
    prepared_ticket: dict[str, Any]
    confirmation_status: ConfirmationStatus
    ticket_result: dict[str, Any]
    ticket_request_id: str
    ticket_thread_id: str
    ticket_creation_status: TicketCreationStatus
    ticket_validation_error: str
