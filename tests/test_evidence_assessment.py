from copy import deepcopy

import pytest

from app.evidence_assessment import assess_evidence


@pytest.fixture
def password_question() -> str:
    return "How do I reset my password?"


@pytest.fixture
def password_chunk() -> dict[str, object]:
    return {
        "id": "password-reset-1",
        "text": "Use the password reset page to choose a new password.",
        "similarity": 0.82,
    }


def test_empty_evidence_is_insufficient(password_question: str) -> None:
    result = assess_evidence(password_question, [])

    assert result["status"] == "INSUFFICIENT"
    assert result["evidence_chunk_count"] == 0
    assert result["relevant_evidence_ids"] == []
    assert result["permits_answer_generation"] is False


def test_one_relevant_chunk_is_sufficient(
    password_question: str,
    password_chunk: dict[str, object],
) -> None:
    result = assess_evidence(password_question, [password_chunk])

    assert result["status"] == "SUFFICIENT"
    assert result["relevant_evidence_ids"] == ["password-reset-1"]
    assert result["signals_used"]["query_term_coverage"] == 1.0
    assert result["permits_answer_generation"] is True


def test_multiple_relevant_chunks_combine_topic_coverage() -> None:
    result = assess_evidence(
        "How do I reset my password and enable MFA?",
        [
            {
                "id": "password-reset",
                "text": "Use the password reset page.",
                "similarity": 0.8,
            },
            {
                "id": "mfa-setup",
                "text": "Enable MFA in your account security settings.",
                "similarity": 0.75,
            },
        ],
    )

    assert result["status"] == "SUFFICIENT"
    assert result["relevant_evidence_ids"] == ["password-reset", "mfa-setup"]
    assert result["signals_used"]["topic_overlap_chunk_count"] == 2


def test_weak_similarity_does_not_permit_answer_generation(
    password_question: str,
    password_chunk: dict[str, object],
) -> None:
    weak_chunk = {**password_chunk, "similarity": 0.39}

    result = assess_evidence(password_question, [weak_chunk])

    assert result["status"] == "PARTIAL"
    assert result["signals_used"]["weak_similarity_chunk_count"] == 1
    assert result["permits_answer_generation"] is False


def test_high_similarity_with_obvious_topic_mismatch_is_insufficient(
    password_question: str,
) -> None:
    result = assess_evidence(
        password_question,
        [{
            "id": "vpn-guide",
            "text": "Connect to the VPN for remote network access.",
            "similarity": 0.95,
        }],
    )

    assert result["status"] == "INSUFFICIENT"
    assert result["relevant_evidence_ids"] == []
    assert result["permits_answer_generation"] is False


def test_partial_topic_coverage_is_not_sufficient() -> None:
    result = assess_evidence(
        "How can I request sick leave and reimbursement?",
        [{
            "id": "sick-leave",
            "text": "Record sick leave in the HR portal.",
            "similarity": 0.72,
        }],
    )

    assert result["status"] == "PARTIAL"
    assert result["signals_used"]["query_term_coverage"] == 0.5
    assert result["permits_answer_generation"] is False


def test_missing_similarity_is_partial_not_proof_of_answerability(
    password_question: str,
    password_chunk: dict[str, object],
) -> None:
    chunk_without_similarity = {
        key: value for key, value in password_chunk.items()
        if key != "similarity"
    }

    result = assess_evidence(password_question, [chunk_without_similarity])

    assert result["status"] == "PARTIAL"
    assert result["signals_used"]["missing_similarity_chunk_count"] == 1
    assert result["permits_answer_generation"] is False


@pytest.mark.parametrize(
    "chunks",
    [
        [None],
        [{"id": "missing-text", "similarity": 0.9}],
        [{"id": "bad-score", "text": "password reset", "similarity": "high"}],
        [{"id": "out-of-range", "text": "password reset", "similarity": 2.0}],
        [{
            "id": "non-finite",
            "text": "password reset",
            "similarity": float("nan"),
        }],
        [{"id": "oversized", "text": "password reset", "similarity": 10**400}],
        [{"id": "", "text": "password reset", "similarity": 0.9}],
    ],
)
def test_malformed_evidence_is_not_sufficient(
    password_question: str,
    chunks: list[object],
) -> None:
    result = assess_evidence(password_question, chunks)

    assert result["status"] != "SUFFICIENT"
    assert result["signals_used"]["malformed_chunk_count"] > 0
    assert result["permits_answer_generation"] is False


def test_result_has_documented_structured_fields(
    password_question: str,
    password_chunk: dict[str, object],
) -> None:
    result = assess_evidence(password_question, [password_chunk])

    assert set(result) == {
        "status",
        "reason",
        "evidence_chunk_count",
        "relevant_evidence_ids",
        "signals_used",
        "permits_answer_generation",
    }
    assert isinstance(result["reason"], str) and result["reason"]
    assert set(result["signals_used"]) == {
        "query_terms",
        "matched_query_terms",
        "query_term_coverage",
        "valid_text_chunk_count",
        "topic_overlap_chunk_count",
        "strong_similarity_chunk_count",
        "weak_similarity_chunk_count",
        "missing_similarity_chunk_count",
        "malformed_chunk_count",
        "similarity_threshold",
    }


def test_assessment_is_deterministic(
    password_question: str,
    password_chunk: dict[str, object],
) -> None:
    chunks = [deepcopy(password_chunk)]
    assert assess_evidence(password_question, chunks) == assess_evidence(
        password_question,
        chunks,
    )


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        "password reset evidence",
        ("password reset",),
        {"id": "password-reset", "text": "password reset", "similarity": 0.9},
    ],
)
def test_unexpected_evidence_container_is_not_sufficient(
    password_question: str,
    evidence: object,
) -> None:
    result = assess_evidence(password_question, evidence)

    assert result["status"] == "INSUFFICIENT"
    assert result["evidence_chunk_count"] in {0, 1}
    assert result["permits_answer_generation"] is False


@pytest.mark.parametrize(
    ("similarity", "expected_status"),
    [
        (True, "PARTIAL"),
        (False, "PARTIAL"),
        ("0.82", "PARTIAL"),
        (None, "PARTIAL"),
        (-1.000002, "PARTIAL"),
        (1.000002, "PARTIAL"),
        (-float("inf"), "PARTIAL"),
        (float("inf"), "PARTIAL"),
    ],
)
def test_boolean_string_missing_and_invalid_similarity_is_fail_closed(
    password_question: str,
    password_chunk: dict[str, object],
    similarity: object,
    expected_status: str,
) -> None:
    chunk = {**password_chunk, "similarity": similarity}

    result = assess_evidence(password_question, [chunk])

    assert result["status"] == expected_status
    assert result["permits_answer_generation"] is False


@pytest.mark.parametrize(
    ("similarity", "expected_status"),
    [
        (0.399, "PARTIAL"),
        (0.40, "SUFFICIENT"),
        (0.400001, "SUFFICIENT"),
        (-1.0, "PARTIAL"),
        (1.0, "SUFFICIENT"),
    ],
)
def test_similarity_threshold_boundaries(
    password_question: str,
    password_chunk: dict[str, object],
    similarity: float,
    expected_status: str,
) -> None:
    chunk = {**password_chunk, "similarity": similarity}

    result = assess_evidence(password_question, [chunk])

    assert result["status"] == expected_status
    assert result["permits_answer_generation"] == (
        expected_status == "SUFFICIENT"
    )


@pytest.mark.parametrize("question", [None, "", "   ", "how please", []])
def test_invalid_or_unassessable_query_is_insufficient(
    question: object,
    password_chunk: dict[str, object],
) -> None:
    result = assess_evidence(question, [password_chunk])

    assert result["status"] == "INSUFFICIENT"
    assert result["permits_answer_generation"] is False


def test_missing_metadata_does_not_change_chunk_text_assessment(
    password_question: str,
) -> None:
    result = assess_evidence(
        password_question,
        [{
            "id": "password-reset",
            "text": "Use the password reset page.",
            "similarity": 0.82,
        }],
    )

    assert result["status"] == "SUFFICIENT"
