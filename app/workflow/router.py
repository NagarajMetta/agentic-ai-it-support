import re

from app.workflow.state import Intent

_TICKET_REQUEST = re.compile(
    r"\b(?:create|open|raise|submit|file|make)\s+"
    r"(?:(?:me|a|an)\s+)*(?:support\s+)?(?:ticket|issue)s?\b"
    r"|\b(?:i need|i want)\s+(?:a|an)\s+(?:support\s+)?(?:ticket|issue)s?\b",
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
    """Route explicit ticket requests before classifying support questions."""
    if not isinstance(question, str) or not question.strip():
        return "clarify"

    if _TICKET_REQUEST.search(question):
        return "ticket"

    has_it_intent = _IT_TERMS.search(question) is not None
    has_hr_intent = _HR_TERMS.search(question) is not None

    if has_it_intent == has_hr_intent:
        return "clarify"
    return "it" if has_it_intent else "hr"
