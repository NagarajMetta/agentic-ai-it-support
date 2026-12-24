import pytest

from app.evaluation import (
    RETRIEVAL_CASES,
    ROUTING_CASES,
    evaluate_response,
    evaluate_retrieval,
    evaluate_routing,
    evaluate_tool_scenario,
)


def test_routing_evaluation_cases_cover_it_hr_and_policy_topics():
    results = evaluate_routing()

    assert len(results) == len(ROUTING_CASES)
    assert all(result.passed for result in results)
    assert {case.expected_intent for case in ROUTING_CASES} == {"it", "hr"}
    assert any("policy" in case.case_id for case in ROUTING_CASES)


@pytest.mark.parametrize("case", RETRIEVAL_CASES, ids=lambda case: case.case_id)
def test_retrieval_evaluation_matches_expected_topic(case):
    chunk = {
        "text": f"Reference information about {case.expected_terms[0]}.",
        "metadata": {"source": f"kb/{case.case_id}.md"},
    }

    result = evaluate_retrieval(case, [chunk])

    assert result.passed
    assert result.checks["expected_topic_retrieved"]
    assert not evaluate_retrieval(case, [{
        "text": "The office is closed on public holidays.",
        "metadata": {"source": "kb/holidays.md"},
    }]).passed


def test_response_evaluation_checks_relevance_and_context_support():
    context = "Employees request reimbursement by submitting receipts."

    result = evaluate_response(
        "How do I request reimbursement?",
        "Employees request reimbursement by submitting receipts.",
        [context],
    )

    assert result.passed
    assert result.checks == {
        "relevance": True,
        "context_support": True,
        "missing_information_handled": True,
        "policy_claims_supported": True,
    }


def test_response_evaluation_requires_abstention_when_context_is_missing():
    result = evaluate_response(
        "How many vacation days are available?",
        "I could not find sufficiently relevant information to answer.",
        [],
    )

    assert result.passed
    assert result.checks["missing_information_handled"]


def test_response_evaluation_flags_unsupported_policy_claims():
    result = evaluate_response(
        "How many sick leave days can I take?",
        "Employees are entitled to 30 sick leave days.",
        ["The sick leave policy is still being reviewed."],
    )

    assert not result.passed
    assert not result.checks["policy_claims_supported"]


@pytest.mark.parametrize(
    ("scenario", "observation"),
    [
        (
            "github_success",
            {
                "status": "created",
                "approval_status": "approved",
                "github_post_count": 1,
                "issue_number": 12,
            },
        ),
        (
            "github_failure",
            {"status": "failed", "issue_number": None},
        ),
        (
            "approval_declined",
            {
                "status": "cancelled",
                "approval_status": "declined",
                "github_post_count": 0,
                "issue_number": None,
            },
        ),
        (
            "approval_accepted",
            {
                "status": "created",
                "approval_status": "approved",
                "github_post_count": 1,
                "issue_number": 12,
            },
        ),
        (
            "duplicate_approval",
            {
                "status": "created",
                "approval_status": "approved",
                "github_post_count": 1,
                "issue_number": 12,
            },
        ),
        (
            "recovery_uncertainty",
            {
                "status": "uncertain",
                "github_post_count": 1,
                "issue_number": None,
            },
        ),
    ],
)
def test_ticket_tool_evaluation_scenarios(scenario, observation):
    assert evaluate_tool_scenario(scenario, observation).passed


def test_duplicate_approval_evaluation_rejects_multiple_posts():
    result = evaluate_tool_scenario(
        "duplicate_approval",
        {
            "status": "created",
            "approval_status": "approved",
            "github_post_count": 2,
            "issue_number": 12,
        },
    )

    assert not result.passed
    assert not result.checks["github_post_count"]


def test_unknown_tool_evaluation_scenario_is_rejected():
    with pytest.raises(ValueError, match="Unknown tool evaluation scenario"):
        evaluate_tool_scenario("unknown", {"status": "created"})
