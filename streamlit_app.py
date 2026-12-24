from __future__ import annotations

from typing import Any
from uuid import uuid4

import streamlit as st
from langgraph.types import Command

from app.workflow.smartdesk_workflow import build_smartdesk_workflow


st.set_page_config(
    page_title="SmartDesk AI",
    page_icon=":material/support_agent:",
    layout="wide",
)


@st.cache_resource
def get_workflow() -> Any:
    return build_smartdesk_workflow()


def get_config() -> dict[str, Any]:
    configurable: dict[str, Any] = {
        "thread_id": st.session_state.thread_id,
    }
    verified_email = st.session_state.get("verified_email", "").strip()
    if verified_email:
        configurable["authenticated_email"] = verified_email
    return {"configurable": configurable}


def interrupt_value(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", ())
    if not interrupts:
        return None
    value = interrupts[0].value
    return value if isinstance(value, dict) else None


def append_message(
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
) -> None:
    message: dict[str, Any] = {"role": role, "content": content}
    if sources:
        message["sources"] = sources
    st.session_state.messages.append(message)


def invoke_workflow(input_value: Any) -> dict[str, Any]:
    try:
        workflow = get_workflow()
        result = workflow.invoke(input_value, config=get_config())
    except Exception as error:
        append_message(
            "assistant",
            "The SmartDesk service could not process this request. "
            "Please verify the local configuration and try again.",
        )
        st.session_state.pending_interrupt = None
        st.toast(
            f"{type(error).__name__}: unable to start workflow",
            icon=":material/error:",
        )
        return {}
    return result if isinstance(result, dict) else {}


def show_result(result: dict[str, Any]) -> None:
    pending = interrupt_value(result)
    st.session_state.pending_interrupt = pending

    escalation_status = result.get("escalation_status")
    if escalation_status in {"hand_off_ready", "declined"}:
        st.session_state.escalation_status = escalation_status
    ticket_creation_status = result.get("ticket_creation_status")
    if ticket_creation_status in {
        "collecting",
        "awaiting_confirmation",
        "creating",
        "created",
        "cancelled",
        "failed",
        "uncertain",
    }:
        st.session_state.escalation_status = "ticket_started"

    answer = result.get("answer")
    active_ticket_interrupt = (
        isinstance(pending, dict)
        and pending.get("kind") in {
            "ticket_details",
            "ticket_confirmation",
        }
    )
    ticket_creation_in_progress = ticket_creation_status in {
        "collecting",
        "awaiting_confirmation",
        "creating",
    }
    if (
        isinstance(answer, str)
        and answer.strip()
        and not active_ticket_interrupt
        and not ticket_creation_in_progress
    ):
        append_message(
            "assistant",
            answer.strip(),
            result.get("sources", []),
        )

    if ticket_creation_status == "failed":
        ticket_result = result.get("ticket_result")
        if isinstance(ticket_result, dict):
            diagnostic_fields = (
                ("Error message", ticket_result.get("error_message")),
                ("Exception class", ticket_result.get("exception_class")),
                ("Failure category", ticket_result.get("failure_category")),
                ("HTTP status", ticket_result.get("http_status")),
            )
            available_diagnostics = [
                (label, value)
                for label, value in diagnostic_fields
                if isinstance(value, (str, int))
                and not isinstance(value, bool)
                and str(value).strip()
            ]
            if available_diagnostics:
                with st.expander("Ticket creation diagnostics"):
                    for label, value in available_diagnostics:
                        st.markdown(f"**{label}:** `{value}`")

    if pending is not None:
        return
    if not result:
        return


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander("Retrieved sources"):
        for source in sources:
            metadata = source.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            source_name = metadata.get("source", "Unknown source")
            source_id = source.get("id", "Unknown ID")
            st.markdown(f"**{source_name}**  \nChunk ID: `{source_id}`")
            text = source.get("text")
            if isinstance(text, str) and text.strip():
                st.caption(text[:500])


def resume(payload: Any) -> None:
    result = invoke_workflow(Command(resume=payload))
    show_result(result)
    st.rerun()


def initiate_ticket_from_escalation() -> None:
    append_message("user", "Please create a support ticket.")
    result = invoke_workflow({"question": "Please create a support ticket."})
    show_result(result)
    st.rerun()


def render_pending_interrupt(pending: dict[str, Any]) -> None:
    kind = pending.get("kind")

    if kind == "escalation_decision":
        reason = pending.get("reason")
        if isinstance(reason, str) and reason:
            st.info(reason)
        st.markdown(pending.get("message", "Would you like to escalate?"))
        col1, col2 = st.columns(2)
        if col1.button("Yes, escalate", use_container_width=True):
            resume("yes")
        if col2.button("No, decline", use_container_width=True):
            resume("no")
        return

    if kind == "ticket_confirmation":
        preview = pending.get("preview")
        if isinstance(preview, dict):
            st.markdown(f"**{preview.get('title', 'Support ticket')}**")
            st.code(preview.get("body", ""), language=None)
        st.markdown(pending.get("message", "Create this ticket?"))
        col1, col2 = st.columns(2)
        if col1.button("Yes, create ticket", use_container_width=True):
            resume("yes")
        if col2.button("No, cancel ticket", use_container_width=True):
            resume("no")
        return

    if kind == "ticket_details":
        missing = pending.get("missing_fields", [])
        if not isinstance(missing, list):
            missing = []
        st.markdown("Provide the required ticket details:")
        with st.form("ticket_details_form", clear_on_submit=False):
            employee_email = st.text_input(
                "Employee email",
                value=st.session_state.get("ticket_employee_email", ""),
            )
            issue_summary = st.text_input(
                "Issue summary",
                value=st.session_state.get("ticket_issue_summary", ""),
            )
            issue_description = st.text_area(
                "Issue description",
                value=st.session_state.get("ticket_issue_description", ""),
            )
            category = st.text_input(
                "Category",
                value=st.session_state.get("ticket_category", ""),
            )
            priority = st.text_input(
                "Priority",
                value=st.session_state.get("ticket_priority", ""),
            )
            submitted = st.form_submit_button("Submit ticket details")
        if submitted:
            st.session_state.ticket_employee_email = employee_email
            st.session_state.ticket_issue_summary = issue_summary
            st.session_state.ticket_issue_description = issue_description
            st.session_state.ticket_category = category
            st.session_state.ticket_priority = priority
            resume({
                "employee_email": employee_email,
                "issue_summary": issue_summary,
                "issue_description": issue_description,
                "category": category,
                "priority": priority,
            })
        return

    if kind == "ticket_status_email":
        st.markdown(pending.get("message", "Enter your employee email."))
        validation_error = pending.get("validation_error")
        if isinstance(validation_error, str) and validation_error:
            st.error(validation_error)
        with st.form("ticket_status_email_form"):
            employee_email = st.text_input("Employee email")
            submitted = st.form_submit_button("Lookup tickets")
        if submitted:
            resume({"employee_email": employee_email})
        return

    if kind == "ticket_status_selection":
        tickets = pending.get("tickets", [])
        if not isinstance(tickets, list) or not tickets:
            st.error("No selectable tickets were returned.")
            return
        options = [
            f"{ticket['choice']}. Ticket #{ticket['number']} - {ticket['title']}"
            for ticket in tickets
            if isinstance(ticket, dict)
        ]
        choice = st.radio(
            "Select a ticket",
            range(1, len(options) + 1),
            format_func=lambda index: options[index - 1],
        )
        if st.button("Show selected ticket", use_container_width=True):
            resume(choice)
        return

    st.error("The workflow requires an unsupported response. Please start a new chat.")


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "verified_email" not in st.session_state:
    st.session_state.verified_email = ""
if "escalation_status" not in st.session_state:
    st.session_state.escalation_status = "not_offered"


with st.sidebar:
    st.header("Session")
    st.caption(f"Thread: `{st.session_state.thread_id}`")

    st.text_input(
        "Development verified email",
        key="verified_email",
        help=(
            "Used only as the trusted authenticated_email context for "
            "ticket status lookup. In production, this must come from "
            "your authentication system."
        ),
    )

    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages = []
        st.session_state.pending_interrupt = None
        st.rerun()

    st.caption(
        "Escalation acceptance does not create a ticket. "
        "Ticket creation requires a separate yes confirmation."
    )


st.title("SmartDesk AI")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))


pending = st.session_state.pending_interrupt
if pending is not None:
    with st.container(border=True):
        render_pending_interrupt(pending)
else:
    if st.session_state.escalation_status == "hand_off_ready":
        if st.button(
            "Create support ticket",
            type="primary",
            use_container_width=True,
        ):
            initiate_ticket_from_escalation()
    prompt = st.chat_input("Ask an IT or HR question...")
    if prompt:
        append_message("user", prompt)
        result = invoke_workflow({"question": prompt})
        show_result(result)
        st.rerun()
