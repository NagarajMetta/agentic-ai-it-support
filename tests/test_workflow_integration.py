import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.workflow.smartdesk_workflow import build_smartdesk_workflow

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def smartdesk_workflow():
    return build_smartdesk_workflow(checkpointer=MemorySaver())


def assert_supported_result(result, question, expected_intent, expected_category):
    actual_intent = result.get("intent")
    assert actual_intent == expected_intent, (
        f"Routing failure for {question!r}: expected {expected_intent!r}, "
        f"got {actual_intent!r}."
    )

    answer = result.get("answer", "")
    assert isinstance(answer, str) and answer.strip(), (
        f"The {expected_intent} specialist returned an empty answer."
    )
    if "service error" in answer.casefold():
        pytest.fail(
            f"Routing succeeded with intent {expected_intent!r}, but the "
            "specialist reported a service error. This is a downstream "
            "retrieval, embedding, or LLM service failure, not a routing failure."
        )

    sources = result.get("sources", [])
    if not sources:
        pytest.fail(
            f"Routing succeeded with intent {expected_intent!r}, but retrieval "
            "returned no sources. Check embeddings, ChromaDB retrieval, and "
            "the configured similarity threshold."
        )

    assert all(
        source.get("metadata", {}).get("category") == expected_category
        for source in sources
    ), (
        f"The {expected_intent} specialist returned sources outside the "
        f"{expected_category!r} category."
    )
    assert all(source.get("text", "").strip() for source in sources)


@pytest.mark.parametrize(
    ("question", "expected_intent", "expected_category"),
    [
        ("How do I reset my company password?", "it", "it"),
        ("I cannot connect to the VPN.", "it", "it"),
        ("How many sick leaves are available?", "hr", "hr"),
        ("What is the work-from-home policy?", "hr", "hr"),
    ],
    ids=["password-reset", "vpn", "sick-leaves", "work-from-home"],
)
def test_supported_questions_route_to_specialist_with_evidence(
    smartdesk_workflow, question, expected_intent, expected_category
):
    result = smartdesk_workflow.invoke(
        {"question": question},
        config={"configurable": {"thread_id": question}},
    )

    assert_supported_result(
        result,
        question,
        expected_intent,
        expected_category,
    )


def test_free_parking_question_is_clarified_without_an_unsupported_answer(
    smartdesk_workflow,
):
    result = smartdesk_workflow.invoke(
        {"question": "Does the company provide free parking?"},
        config={
            "configurable": {
                "thread_id": "integration-free-parking",
            }
        },
    )

    assert result.get("intent") == "clarify", (
        "Routing failure: an out-of-scope question should be clarified."
    )
    assert result.get("answer", "").strip()
    assert "please clarify" in result["answer"].casefold()
    assert result.get("sources") == []
