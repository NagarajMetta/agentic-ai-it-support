from copy import deepcopy

import pytest

from app.evidence_assessment import EvidenceAssessment, assess_evidence
from app.grounded_response_validation import (
    GroundedResponse,
    validate_grounded_response,
)


@pytest.fixture
def sufficient_evidence() -> tuple[list[dict[str, object]], EvidenceAssessment]:
    chunks: list[dict[str, object]] = [{
        "id": "password-reset-1",
        "text": "Use the password reset page to choose a new password.",
        "similarity": 0.82,
    }]
    assessment = assess_evidence("How do I reset my password?", chunks)
    return chunks, assessment


@pytest.fixture
def valid_response() -> GroundedResponse:
    return {
        "answer": "Use the password reset page to choose a new password.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["password-reset-1"],
        "is_abstention": False,
        "reason": None,
    }


def test_valid_answer_with_valid_evidence_id(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    chunks, assessment = sufficient_evidence

    result = validate_grounded_response(
        valid_response,
        [str(chunk["id"]) for chunk in chunks],
        assessment,
    )

    assert result["valid"] is True
    assert result["response"] == valid_response
    assert "semantic grounding is not established" in result["reason"]


def test_valid_answer_can_cite_multiple_evidence_ids() -> None:
    chunks: list[dict[str, object]] = [
        {
            "id": "password-reset",
            "text": "Use the password reset page.",
            "similarity": 0.8,
        },
        {
            "id": "mfa-setup",
            "text": "Enable MFA in account security settings.",
            "similarity": 0.75,
        },
    ]
    assessment = assess_evidence(
        "How do I reset my password and enable MFA?",
        chunks,
    )
    response: GroundedResponse = {
        "answer": "Reset your password and enable MFA in account settings.",
        "evidence_status": "SUFFICIENT",
        "cited_source_ids": ["password-reset", "mfa-setup"],
        "is_abstention": False,
        "reason": None,
    }

    result = validate_grounded_response(
        response,
        ["password-reset", "mfa-setup"],
        assessment,
    )

    assert result["valid"] is True


def test_unknown_evidence_id_is_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    response = {**valid_response, "cited_source_ids": ["unknown-id"]}

    result = validate_grounded_response(
        response,
        ["password-reset-1"],
        assessment,
    )

    assert result["valid"] is False
    assert result["response"] is None
    assert "was not retrieved" in result["reason"]


def test_non_abstaining_answer_requires_citations(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    response = {**valid_response, "cited_source_ids": []}

    result = validate_grounded_response(response, ["password-reset-1"], assessment)

    assert result["valid"] is False
    assert "must cite at least one" in result["reason"]


def test_empty_answer_is_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    response = {**valid_response, "answer": "  "}

    result = validate_grounded_response(
        response,
        ["password-reset-1"],
        assessment,
    )

    assert result["valid"] is False
    assert "non-empty string" in result["reason"]


@pytest.mark.parametrize(
    "response",
    [
        None,
        {"answer": "An answer with missing contract fields."},
        {
            "answer": "Answer.",
            "evidence_status": "SUFFICIENT",
            "cited_source_ids": ["password-reset-1"],
            "is_abstention": "false",
            "reason": None,
        },
    ],
)
def test_malformed_response_is_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    response: object,
) -> None:
    chunks, assessment = sufficient_evidence

    result = validate_grounded_response(
        response,
        [str(chunk["id"]) for chunk in chunks],
        assessment,
    )

    assert result["valid"] is False
    assert result["response"] is None


def test_insufficient_evidence_rejects_non_abstaining_answer() -> None:
    assessment = assess_evidence("How do I reset my password?", [])
    response: GroundedResponse = {
        "answer": "Use the password reset page.",
        "evidence_status": "INSUFFICIENT",
        "cited_source_ids": [],
        "is_abstention": False,
        "reason": None,
    }

    result = validate_grounded_response(response, [], assessment)

    assert result["valid"] is False
    assert "requires abstention" in result["reason"]


def test_insufficient_evidence_accepts_abstention() -> None:
    assessment = assess_evidence("How do I reset my password?", [])
    response: GroundedResponse = {
        "answer": "I could not find enough information to answer.",
        "evidence_status": "INSUFFICIENT",
        "cited_source_ids": [],
        "is_abstention": True,
        "reason": "No evidence was retrieved.",
    }

    result = validate_grounded_response(response, [], assessment)

    assert result["valid"] is True


def test_partial_evidence_requires_abstention() -> None:
    chunks: list[dict[str, object]] = [{
        "id": "sick-leave",
        "text": "Record sick leave in the HR portal.",
        "similarity": 0.72,
    }]
    assessment = assess_evidence(
        "How can I request sick leave and reimbursement?",
        chunks,
    )
    response: GroundedResponse = {
        "answer": "I found information about sick leave, but not reimbursement.",
        "evidence_status": "PARTIAL",
        "cited_source_ids": [],
        "is_abstention": True,
        "reason": "The retrieved evidence only partially covers the question.",
    }

    result = validate_grounded_response(response, ["sick-leave"], assessment)

    assert assessment["status"] == "PARTIAL"
    assert result["valid"] is True


def test_partial_evidence_rejects_non_abstaining_answer() -> None:
    chunks: list[dict[str, object]] = [{
        "id": "sick-leave",
        "text": "Record sick leave in the HR portal.",
        "similarity": 0.72,
    }]
    assessment = assess_evidence(
        "How can I request sick leave and reimbursement?",
        chunks,
    )
    response: GroundedResponse = {
        "answer": "Submit a reimbursement request in the HR portal.",
        "evidence_status": "PARTIAL",
        "cited_source_ids": ["sick-leave"],
        "is_abstention": False,
        "reason": None,
    }

    result = validate_grounded_response(response, ["sick-leave"], assessment)

    assert result["valid"] is False
    assert "does not permit" in result["reason"]


def test_response_status_must_match_assessment(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    response = {**valid_response, "evidence_status": "PARTIAL"}

    result = validate_grounded_response(
        response,
        ["password-reset-1"],
        assessment,
    )

    assert result["valid"] is False
    assert "does not match" in result["reason"]


def test_duplicate_response_citations_are_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    response = {
        **valid_response,
        "cited_source_ids": ["password-reset-1", "password-reset-1"],
    }

    result = validate_grounded_response(
        response,
        ["password-reset-1"],
        assessment,
    )

    assert result["valid"] is False
    assert "duplicate IDs" in result["reason"]


def test_duplicate_retrieved_ids_are_treated_as_one_identifier(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    retrieved_ids = ["password-reset-1", "password-reset-1"]

    first = validate_grounded_response(
        valid_response,
        retrieved_ids,
        assessment,
    )
    second = validate_grounded_response(
        valid_response,
        retrieved_ids,
        assessment,
    )

    assert first["valid"] is True
    assert first == second


def test_malformed_assessment_is_rejected(
    valid_response: GroundedResponse,
) -> None:
    result = validate_grounded_response(
        valid_response,
        ["password-reset-1"],
        {"status": "UNKNOWN"},
    )

    assert result["valid"] is False
    assert result["response"] is None
    assert "invalid status" in result["reason"]


def test_validation_is_deterministic(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    chunks, assessment = sufficient_evidence
    response = deepcopy(valid_response)
    retrieved_ids = [str(chunk["id"]) for chunk in chunks]

    first = validate_grounded_response(response, retrieved_ids, assessment)
    second = validate_grounded_response(response, retrieved_ids, assessment)

    assert first == second


@pytest.mark.parametrize(
    ("response", "reason_fragment"),
    [
        (
            {
                "answer": "Use the password reset page.",
                "evidence_status": "SUFFICIENT",
                "cited_source_ids": ["password-reset-1"],
                "is_abstention": False,
                "reason": None,
                "extra": True,
            },
            "required structured contract",
        ),
        ({}, "required structured contract"),
        (
            {
                "answer": "Use the password reset page.",
                "evidence_status": "SUFFICIENT",
                "cited_source_ids": ["password-reset-1"],
                "is_abstention": False,
                "reason": "",
            },
            "reason must be",
        ),
        (
            {
                "answer": "Use the password reset page.",
                "evidence_status": "SUFFICIENT",
                "cited_source_ids": [123],
                "is_abstention": False,
                "reason": None,
            },
            "non-empty strings",
        ),
        (
            {
                "answer": "Use the password reset page.",
                "evidence_status": "SUFFICIENT",
                "cited_source_ids": ["password-reset-1", ""],
                "is_abstention": False,
                "reason": None,
            },
            "non-empty strings",
        ),
    ],
)
def test_extra_and_unexpected_response_fields_are_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    response: object,
    reason_fragment: str,
) -> None:
    chunks, assessment = sufficient_evidence

    result = validate_grounded_response(
        response,
        [str(chunk["id"]) for chunk in chunks],
        assessment,
    )

    assert result["valid"] is False
    assert result["response"] is None
    assert reason_fragment in result["reason"]


@pytest.mark.parametrize(
    ("retrieved_ids", "reason_fragment"),
    [
        (None, "must be a list"),
        (("password-reset-1",), "must be a list"),
        ([""], "non-empty strings"),
        ([123], "non-empty strings"),
    ],
)
def test_malformed_retrieved_id_containers_are_rejected(
    valid_response: GroundedResponse,
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    retrieved_ids: object,
    reason_fragment: str,
) -> None:
    _, assessment = sufficient_evidence

    result = validate_grounded_response(
        valid_response,
        retrieved_ids,
        assessment,
    )

    assert result["valid"] is False
    assert reason_fragment in result["reason"]


@pytest.mark.parametrize(
    ("assessment", "reason_fragment"),
    [
        (None, "must be a mapping"),
        ({}, "invalid status"),
        (
            {
                "status": "SUFFICIENT",
                "permits_answer_generation": False,
                "evidence_chunk_count": 1,
                "reason": "Enough evidence.",
                "relevant_evidence_ids": ["password-reset-1"],
                "signals_used": {},
            },
            "conflict",
        ),
        (
            {
                "status": "SUFFICIENT",
                "permits_answer_generation": True,
                "evidence_chunk_count": True,
                "reason": "Enough evidence.",
                "relevant_evidence_ids": ["password-reset-1"],
                "signals_used": {},
            },
            "invalid evidence count",
        ),
        (
            {
                "status": "SUFFICIENT",
                "permits_answer_generation": True,
                "evidence_chunk_count": 1,
                "reason": "",
                "relevant_evidence_ids": ["password-reset-1"],
                "signals_used": {},
            },
            "invalid reason",
        ),
        (
            {
                "status": "SUFFICIENT",
                "permits_answer_generation": True,
                "evidence_chunk_count": 1,
                "reason": "Enough evidence.",
                "relevant_evidence_ids": ["unknown-id"],
                "signals_used": {},
            },
            "not retrieved",
        ),
    ],
)
def test_malformed_assessment_shapes_are_rejected(
    valid_response: GroundedResponse,
    assessment: object,
    reason_fragment: str,
) -> None:
    result = validate_grounded_response(
        valid_response,
        ["password-reset-1"],
        assessment,
    )

    assert result["valid"] is False
    assert result["response"] is None
    assert reason_fragment in result["reason"]


def test_conflicting_assessment_status_and_response_status_is_rejected(
    sufficient_evidence: tuple[list[dict[str, object]], EvidenceAssessment],
    valid_response: GroundedResponse,
) -> None:
    _, assessment = sufficient_evidence
    conflicting_assessment = {
        **assessment,
        "status": "PARTIAL",
        "permits_answer_generation": False,
    }

    result = validate_grounded_response(
        valid_response,
        ["password-reset-1"],
        conflicting_assessment,
    )

    assert result["valid"] is False
    assert "does not match" in result["reason"]
