"""Integrity validation for structured responses and retrieved evidence IDs.

Passing validation confirms only response structure, assessment compatibility,
and source-ID membership. It does not establish semantic grounding.
"""

from collections.abc import Mapping
from typing import TypedDict

from app.evidence_assessment import EvidenceStatus

_RESPONSE_FIELDS = {
    "answer",
    "evidence_status",
    "cited_source_ids",
    "is_abstention",
    "reason",
}


class GroundedResponse(TypedDict):
    answer: str
    evidence_status: EvidenceStatus
    cited_source_ids: list[str]
    is_abstention: bool
    reason: str | None


class GroundedResponseValidationResult(TypedDict):
    valid: bool
    reason: str
    response: GroundedResponse | None


class _AssessmentSummary(TypedDict):
    status: EvidenceStatus
    permits_answer_generation: bool


def validate_grounded_response(
    response: object,
    retrieved_evidence_ids: object,
    assessment: object,
) -> GroundedResponseValidationResult:
    """Validate response integrity against retrieved IDs and evidence status.

    Duplicate retrieved IDs are treated as one available identifier. Duplicate
    response citations are rejected rather than silently rewritten.
    """
    available_ids, error = _read_id_list(
        retrieved_evidence_ids,
        field_name="retrieved evidence IDs",
        reject_duplicates=False,
    )
    if error is not None:
        return _invalid(error)

    parsed_assessment, error = _read_assessment(assessment, set(available_ids))
    if error is not None:
        return _invalid(error)
    if parsed_assessment is None:
        return _invalid("Evidence assessment could not be validated.")

    parsed_response, error = _read_response(response)
    if error is not None:
        return _invalid(error)
    if parsed_response is None:
        return _invalid("Response could not be validated.")

    if parsed_response["evidence_status"] != parsed_assessment["status"]:
        return _invalid("Response evidence status does not match the assessment.")

    available_id_set = set(available_ids)
    for source_id in parsed_response["cited_source_ids"]:
        if source_id not in available_id_set:
            return _invalid("Response cites an evidence ID that was not retrieved.")

    if (
        parsed_assessment["status"] == "INSUFFICIENT"
        and not parsed_response["is_abstention"]
    ):
        return _invalid("An insufficient evidence assessment requires abstention.")
    if (
        not parsed_assessment["permits_answer_generation"]
        and not parsed_response["is_abstention"]
    ):
        return _invalid("The assessment does not permit a non-abstaining answer.")
    if (
        not parsed_response["is_abstention"]
        and not parsed_response["cited_source_ids"]
    ):
        return _invalid("A non-abstaining answer must cite at least one evidence ID.")

    return {
        "valid": True,
        "reason": (
            "Response structure, assessment status, and evidence references "
            "are valid; semantic grounding is not established."
        ),
        "response": parsed_response,
    }


def _read_id_list(
    value: object,
    *,
    field_name: str,
    reject_duplicates: bool,
) -> tuple[list[str], str | None]:
    if not isinstance(value, list):
        return [], f"{field_name.capitalize()} must be a list."

    ids: list[str] = []
    seen: set[str] = set()
    for source_id in value:
        if not isinstance(source_id, str) or not source_id.strip():
            return [], f"{field_name.capitalize()} must contain non-empty strings."
        if source_id in seen:
            if reject_duplicates:
                return [], f"{field_name.capitalize()} contain duplicate IDs."
            continue
        ids.append(source_id)
        seen.add(source_id)
    return ids, None


def _read_assessment(
    value: object,
    available_ids: set[str],
) -> tuple[_AssessmentSummary | None, str | None]:
    if not isinstance(value, Mapping):
        return None, "Evidence assessment must be a mapping."

    status = _read_status(value.get("status"))
    if status is None:
        return None, "Evidence assessment has an invalid status."

    permits = value.get("permits_answer_generation")
    if not isinstance(permits, bool):
        return None, "Evidence assessment has an invalid answer-generation flag."
    if permits != (status == "SUFFICIENT"):
        return None, "Evidence assessment status and answer-generation flag conflict."

    evidence_count = value.get("evidence_chunk_count")
    if (
        isinstance(evidence_count, bool)
        or not isinstance(evidence_count, int)
        or evidence_count < 0
    ):
        return None, "Evidence assessment has an invalid evidence count."

    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "Evidence assessment has an invalid reason."
    signals = value.get("signals_used")
    if not isinstance(signals, Mapping):
        return None, "Evidence assessment has invalid signals."

    relevant_ids, error = _read_id_list(
        value.get("relevant_evidence_ids"),
        field_name="assessment evidence IDs",
        reject_duplicates=True,
    )
    if error is not None:
        return None, error
    if any(source_id not in available_ids for source_id in relevant_ids):
        return None, "Evidence assessment references an ID that was not retrieved."
    if status == "SUFFICIENT" and (evidence_count == 0 or not relevant_ids):
        return None, "Sufficient evidence assessment has no identified evidence."

    return {
        "status": status,
        "permits_answer_generation": permits,
    }, None


def _read_response(value: object) -> tuple[GroundedResponse | None, str | None]:
    if not isinstance(value, Mapping):
        return None, "Response must be a mapping."
    if set(value.keys()) != _RESPONSE_FIELDS:
        return None, "Response does not match the required structured contract."

    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "Response answer must be a non-empty string."

    status = _read_status(value.get("evidence_status"))
    if status is None:
        return None, "Response has an invalid evidence status."

    cited_ids, error = _read_id_list(
        value.get("cited_source_ids"),
        field_name="response citations",
        reject_duplicates=True,
    )
    if error is not None:
        return None, error

    is_abstention = value.get("is_abstention")
    if not isinstance(is_abstention, bool):
        return None, "Response abstention flag must be a boolean."

    reason = value.get("reason")
    if reason is not None and (
        not isinstance(reason, str) or not reason.strip()
    ):
        return None, "Response reason must be non-empty text or null."

    return {
        "answer": answer,
        "evidence_status": status,
        "cited_source_ids": cited_ids,
        "is_abstention": is_abstention,
        "reason": reason,
    }, None


def _read_status(value: object) -> EvidenceStatus | None:
    if not isinstance(value, str):
        return None
    if value == "SUFFICIENT":
        return "SUFFICIENT"
    if value == "PARTIAL":
        return "PARTIAL"
    if value == "INSUFFICIENT":
        return "INSUFFICIENT"
    return None


def _invalid(reason: str) -> GroundedResponseValidationResult:
    return {
        "valid": False,
        "reason": reason,
        "response": None,
    }
