from typing import Any, Literal, TypedDict

Intent = Literal["it", "hr", "ticket", "ticket_status", "clarify"]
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
EscalationStatus = Literal[
    "not_offered",
    "offered",
    "accepted",
    "declined",
    "hand_off_ready",
]
EscalationDecision = Literal["pending", "accepted", "declined", "unclear"]
KnowledgeStatus = Literal[
    "answered",
    "insufficient",
    "partial",
    "validation_failed",
    "retrieval_failed",
    "llm_failed",
]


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
    ticket_status_tickets: list[dict[str, Any]]
    ticket_status_validation_error: str
    ticket_status_status: Literal[
        "collecting",
        "ready",
        "selecting",
        "completed",
        "failed",
        "unauthorized",
    ]
    ticket_status_selected: dict[str, Any]
    knowledge_status: KnowledgeStatus
    escalation_status: EscalationStatus
    escalation_decision: EscalationDecision
    escalation_reason: str
    escalation_thread_id: str
