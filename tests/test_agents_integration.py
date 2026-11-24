import pytest

from app.agents import HRSupportAgent, ITSupportAgent, RAGKnowledgeAgent


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def it_agent():
    return ITSupportAgent()


@pytest.fixture(scope="module")
def hr_agent():
    return HRSupportAgent()


@pytest.fixture(scope="module")
def rag_agent():
    return RAGKnowledgeAgent()


def assert_supported_result(result, category, expected_source):
    assert result["answer"].strip()

    sources = result["sources"]
    assert sources
    assert all(
        source["metadata"].get("category") == category
        for source in sources
    )
    matching_sources = [
        source
        for source in sources
        if source["metadata"].get("source", "").endswith(expected_source)
    ]
    assert matching_sources
    assert all(source["text"].strip() for source in matching_sources)


def test_it_password_reset_uses_relevant_source(it_agent):
    result = it_agent.answer("How do I reset my company password?")

    assert_supported_result(
        result,
        "it",
        "it/password_reset.md",
    )


def test_it_vpn_uses_vpn_source(it_agent):
    result = it_agent.answer(
        "NovaConnect VPN fails to connect. What troubleshooting steps can I try?"
    )

    assert_supported_result(
        result,
        "it",
        "it/vpn_support.md",
    )


def test_hr_sick_leave_uses_relevant_source(hr_agent):
    result = hr_agent.answer(
        "What should I do if I am too sick to work?"
    )

    assert_supported_result(
        result,
        "hr",
        "hr/leave_policy.md",
    )


def test_hr_work_from_home_uses_wfh_source(hr_agent):
    result = hr_agent.answer(
        "How many days may I work from home, and how do I request them?"
    )

    assert_supported_result(
        result,
        "hr",
        "hr/work_from_home_policy.md",
    )


def test_free_parking_question_does_not_get_an_unsupported_answer(rag_agent):
    result = rag_agent.answer(
        "Does the company provide free parking at the office?"
    )

    assert result["sources"] == []
    assert "could not find sufficiently relevant information" in (
        result["answer"].casefold()
    )
