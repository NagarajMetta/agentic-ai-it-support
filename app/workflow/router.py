import re

from app.workflow.state import Intent

_TICKET_REQUEST = re.compile(
    r"\b(?:create|open|raise|submit|file|make)\s+"
    r"(?:(?:me|a|an)\s+)*(?:support\s+)?(?:ticket|issue)s?\b"
    r"|\b(?:i need|i want)\s+(?:a|an)\s+(?:support\s+)?(?:ticket|issue)s?\b",
    re.IGNORECASE,
)
_TICKET_STATUS_REQUEST = re.compile(
    r"\b(?:status|state)\b.{0,40}\b(?:tickets?|issues?|requests?)\b"
    r"|\b(?:tickets?|issues?|requests?)\b.{0,40}\b(?:status|state)\b"
    r"|\b(?:check|track|show|list|get|view)\b.{0,35}"
    r"\b(?:my\s+)?(?:open\s+|closed\s+|resolved\s+)?"
    r"(?:support\s+)?(?:tickets?|issues?|requests?)\b"
    r"|\b(?:is|are)\b.{0,30}\b(?:my\s+)?(?:tickets?|issues?|requests?)\b"
    r".{0,25}\b(?:resolved|closed|open|updated)\b"
    r"|\b(?:update|progress)\b.{0,30}\b(?:my\s+)?"
    r"(?:support\s+)?(?:ticket|issue|request)\b"
    r"|\bwhat happened to\b.{0,30}\b(?:my\s+)?"
    r"(?:previous|last|earlier)\s+(?:support\s+)?"
    r"(?:ticket|issue|request)\b",
    re.IGNORECASE,
)
_IT_TERMS = re.compile(
    r"\b(?:passwords?|vpn|laptops?|computers?|software|network(?:ing)?|"
    r"wi[\s-]?fi|internet|printers?|devices?|email|hardware|"
    r"technical support)\b",
    re.IGNORECASE,
)
_HR_TERMS = re.compile(
    r"\b(?:sick[\s-]+leaves?|annual[\s-]+leaves?|casual[\s-]+leaves?|"
    r"leaves?|time[\s-]+off|payroll|salary|salaries|benefits?|"
    r"work(?:ing)?[\s-]+from[\s-]+home|human resources|hr|"
    r"reimbursement|paid time off|vacation|payslips?)\b",
    re.IGNORECASE,
)


def route_intent(question: str) -> Intent:
    """Route ticket status and creation before classifying support questions."""
    if not isinstance(question, str) or not question.strip():
        return "clarify"

    if _TICKET_STATUS_REQUEST.search(question):
        return "ticket_status"

    if _TICKET_REQUEST.search(question):
        return "ticket"

    has_it_intent = _IT_TERMS.search(question) is not None
    has_hr_intent = _HR_TERMS.search(question) is not None

    if has_it_intent == has_hr_intent:
        return "clarify"
    return "it" if has_it_intent else "hr"
