"""Deterministic evaluation cases for routing, retrieval, responses, and tools."""

import re
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from app.workflow.router import route_intent


@dataclass(frozen=True)
class EvaluationResult:
    case_id: str
    passed: bool
    checks: dict[str, bool]


@dataclass(frozen=True)
class RoutingCase:
    case_id: str
    question: str
    expected_intent: Literal["it", "hr"]


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    query: str
    expected_terms: tuple[str, ...]


class ToolObservation(TypedDict, total=False):
    status: str
    approval_status: str
    github_post_count: int
    issue_number: int | None


ROUTING_CASES = (
    RoutingCase("vpn", "How do I connect to the company VPN?", "it"),
    RoutingCase("software_access", "I need access to design software.", "it"),
    RoutingCase("password_reset", "How can I reset my password?", "it"),
    RoutingCase("sick_leave_policy", "What is the sick leave policy?", "hr"),
    RoutingCase("reimbursement_policy", "How do I request reimbursement?", "hr"),
)

RETRIEVAL_CASES = (
    RetrievalCase(
        "password_reset",
        "How do I reset my password?",
        ("password", "reset"),
    ),
    RetrievalCase(
        "vpn",
        "How do I connect to the VPN?",
        ("vpn", "virtual private network"),
    ),
    RetrievalCase(
        "sick_leave",
        "How much sick leave can I take?",
        ("sick leave", "sick-leave"),
    ),
    RetrievalCase(
        "reimbursement",
        "How do I claim reimbursement?",
        ("reimbursement", "expense claim"),
    ),
    RetrievalCase(
        "software_access",
        "How do I request software access?",
        ("software access", "software request", "application access"),
    ),
)

_ABSTENTION_PHRASES = (
    "could not find",
    "don't have enough information",
    "do not have enough information",
    "cannot answer from the available information",
    "can't answer from the available information",
)
_POLICY_CLAIM = re.compile(
    r"\b(?:must(?: not)?|is required to|are required to|"
    r"eligible for|entitled to|will receive|up to \d+(?:\.\d+)?\s+"
    r"(?:days?|weeks?|months?|dollars?))\b[^.!?]*",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z0-9]+")

_TOOL_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "github_success": {
        "status": "created",
        "approval_status": "approved",
        "github_post_count": 1,
        "issue_created": True,
    },
    "github_failure": {
        "status": "failed",
        "issue_created": False,
    },
    "approval_declined": {
        "status": "cancelled",
        "approval_status": "declined",
        "github_post_count": 0,
        "issue_created": False,
    },
    "approval_accepted": {
        "status": "created",
        "approval_status": "approved",
        "github_post_count": 1,
        "issue_created": True,
    },
    "duplicate_approval": {
        "status": "created",
        "approval_status": "approved",
        "github_post_count": 1,
        "issue_created": True,
    },
    "recovery_uncertainty": {
        "status": "uncertain",
        "github_post_count": 1,
        "issue_created": False,
    },
}


def evaluate_routing(cases: tuple[RoutingCase, ...] = ROUTING_CASES) -> list[EvaluationResult]:
    """Compare deterministic routing outcomes with the expected intents."""
    results = []
    for case in cases:
        actual = route_intent(case.question)
        results.append(EvaluationResult(
            case_id=case.case_id,
            passed=actual == case.expected_intent,
            checks={"expected_intent": actual == case.expected_intent},
        ))
    return results


def evaluate_retrieval(
    case: RetrievalCase,
    chunks: list[dict[str, Any]],
) -> EvaluationResult:
    """Check whether retrieved chunk text or source metadata matches a topic."""
    retrieved_text = " ".join(
        " ".join((
            str(chunk.get("text", "")),
            str(chunk.get("metadata", {}).get("source", "")),
            str(chunk.get("metadata", {}).get("topic", "")),
        ))
        for chunk in chunks
    ).casefold()
    topic_found = any(
        expected.casefold() in retrieved_text
        for expected in case.expected_terms
    )
    return EvaluationResult(
        case_id=case.case_id,
        passed=topic_found,
        checks={"expected_topic_retrieved": topic_found},
    )


def evaluate_response(
    question: str,
    answer: str,
    contexts: list[str],
) -> EvaluationResult:
    """Apply simple lexical relevance, support, abstention, and policy checks."""
    answer_words = set(_WORD.findall(answer.casefold()))
    question_words = {
        word for word in _WORD.findall(question.casefold()) if len(word) > 2
    }
    context_text = " ".join(contexts).casefold()
    context_words = set(_WORD.findall(context_text))
    answer_content_words = {
        word for word in answer_words if len(word) > 2
    }

    has_abstention = any(
        phrase in answer.casefold() for phrase in _ABSTENTION_PHRASES
    )
    relevance = bool(question_words & answer_words) or (
        not contexts and has_abstention
    )
    context_support = (
        not contexts
        or (
            bool(answer_content_words)
            and len(answer_content_words & context_words)
            / len(answer_content_words)
            >= 0.3
        )
    )
    missing_information_handled = bool(contexts) or has_abstention
    unsupported_claims = [
        claim.strip()
        for claim in _POLICY_CLAIM.findall(answer)
        if claim.strip().casefold() not in context_text
    ]
    policy_claims_supported = not unsupported_claims
    checks = {
        "relevance": relevance,
        "context_support": context_support,
        "missing_information_handled": missing_information_handled,
        "policy_claims_supported": policy_claims_supported,
    }
    return EvaluationResult(
        case_id="response",
        passed=all(checks.values()),
        checks=checks,
    )


def evaluate_tool_scenario(
    scenario: str,
    observation: ToolObservation,
) -> EvaluationResult:
    """Check observed ticket/tool outcomes against duplicate-safe invariants."""
    if scenario not in _TOOL_EXPECTATIONS:
        raise ValueError(f"Unknown tool evaluation scenario: {scenario}")
    expected = _TOOL_EXPECTATIONS[scenario]
    checks: dict[str, bool] = {}
    for field in ("status", "approval_status", "github_post_count"):
        if field in expected:
            checks[field] = observation.get(field) == expected[field]
    if "issue_created" in expected:
        checks["issue_created"] = (
            (observation.get("issue_number") is not None)
            == expected["issue_created"]
        )
    return EvaluationResult(
        case_id=scenario,
        passed=all(checks.values()),
        checks=checks,
    )
