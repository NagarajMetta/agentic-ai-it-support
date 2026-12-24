"""Deterministic, lexical evidence sufficiency signals for retrieved chunks.

This helper does not establish factual grounding or semantic entailment.
Exact-token overlap can miss valid paraphrases; uncertain cases fail closed.
"""

import re
from collections.abc import Mapping
from math import isfinite
from typing import Any, Literal, TypedDict

EvidenceStatus = Literal["SUFFICIENT", "PARTIAL", "INSUFFICIENT"]

MIN_SIMILARITY = 0.40
MIN_QUERY_TERM_COVERAGE = 0.60

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "help", "how", "i", "in", "into", "is", "it", "me", "my",
    "of", "on", "or", "our", "please", "should", "so", "support", "that",
    "the", "their", "them", "there", "these", "they", "this", "those", "to",
    "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
})


class EvidenceAssessmentSignals(TypedDict):
    query_terms: list[str]
    matched_query_terms: list[str]
    query_term_coverage: float
    valid_text_chunk_count: int
    topic_overlap_chunk_count: int
    strong_similarity_chunk_count: int
    weak_similarity_chunk_count: int
    missing_similarity_chunk_count: int
    malformed_chunk_count: int
    similarity_threshold: float


class EvidenceAssessment(TypedDict):
    status: EvidenceStatus
    reason: str
    evidence_chunk_count: int
    relevant_evidence_ids: list[str]
    signals_used: EvidenceAssessmentSignals
    permits_answer_generation: bool


def assess_evidence(
    question: str,
    chunks: list[dict[str, Any]],
) -> EvidenceAssessment:
    """Assess lexical topic overlap and retrieval signals without external calls.

    Similarity is treated only as a retrieval floor. It is not a probability.
    Only ``SUFFICIENT`` permits future answer generation; the other statuses
    fail closed. The result is a heuristic and does not prove grounding.
    """
    evidence_count = len(chunks) if isinstance(chunks, list) else 0
    malformed_count = 0 if isinstance(chunks, list) else 1
    query_terms = _content_terms(question)
    matched_terms: set[str] = set()
    relevant_ids: list[str] = []
    seen_ids: set[str] = set()
    valid_text_count = 0
    overlap_chunk_count = 0
    strong_chunk_count = 0
    weak_chunk_count = 0
    missing_similarity_count = 0

    for chunk in chunks if isinstance(chunks, list) else ():
        if not isinstance(chunk, Mapping):
            malformed_count += 1
            continue

        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            malformed_count += 1
            continue

        valid_text_count += 1
        chunk_terms = set(_content_terms(text))
        chunk_matches = [term for term in query_terms if term in chunk_terms]
        matched_terms.update(chunk_matches)

        chunk_id = chunk.get("id")
        valid_id = isinstance(chunk_id, str) and bool(chunk_id.strip())
        if not valid_id:
            malformed_count += 1

        similarity, similarity_state = _read_similarity(chunk)
        if similarity_state == "missing":
            missing_similarity_count += 1
        elif similarity_state == "malformed":
            malformed_count += 1

        if not chunk_matches:
            continue

        overlap_chunk_count += 1
        if valid_id and chunk_id not in seen_ids:
            relevant_ids.append(chunk_id)
            seen_ids.add(chunk_id)

        if similarity_state == "valid" and similarity is not None:
            if similarity >= MIN_SIMILARITY:
                if valid_id:
                    strong_chunk_count += 1
            else:
                weak_chunk_count += 1

    matched_query_terms = [
        term for term in query_terms if term in matched_terms
    ]
    coverage = (
        len(matched_query_terms) / len(query_terms)
        if query_terms
        else 0.0
    )
    signals: EvidenceAssessmentSignals = {
        "query_terms": query_terms,
        "matched_query_terms": matched_query_terms,
        "query_term_coverage": round(coverage, 3),
        "valid_text_chunk_count": valid_text_count,
        "topic_overlap_chunk_count": overlap_chunk_count,
        "strong_similarity_chunk_count": strong_chunk_count,
        "weak_similarity_chunk_count": weak_chunk_count,
        "missing_similarity_chunk_count": missing_similarity_count,
        "malformed_chunk_count": malformed_count,
        "similarity_threshold": MIN_SIMILARITY,
    }

    status, reason = _classify(
        evidence_count=evidence_count,
        query_terms=query_terms,
        matched_query_terms=matched_query_terms,
        valid_text_count=valid_text_count,
        strong_chunk_count=strong_chunk_count,
        malformed_count=malformed_count,
    )
    return {
        "status": status,
        "reason": reason,
        "evidence_chunk_count": evidence_count,
        "relevant_evidence_ids": relevant_ids,
        "signals_used": signals,
        "permits_answer_generation": status == "SUFFICIENT",
    }


def _classify(
    *,
    evidence_count: int,
    query_terms: list[str],
    matched_query_terms: list[str],
    valid_text_count: int,
    strong_chunk_count: int,
    malformed_count: int,
) -> tuple[EvidenceStatus, str]:
    if evidence_count == 0:
        return "INSUFFICIENT", "No evidence chunks were retrieved."
    if valid_text_count == 0:
        return "INSUFFICIENT", "No usable evidence text was available."
    if not query_terms:
        return "INSUFFICIENT", "The question has no assessable content terms."
    if not matched_query_terms:
        return (
            "INSUFFICIENT",
            "Retrieved text has no lexical topic overlap with the question; "
            "similarity alone is not enough.",
        )
    if (
        strong_chunk_count > 0
        and len(matched_query_terms) / len(query_terms)
        >= MIN_QUERY_TERM_COVERAGE
    ):
        return (
            "SUFFICIENT",
            "Retrieved text overlaps most query terms and an identified "
            "matching chunk meets the retrieval similarity floor. This is "
            "not proof of answerability or grounding.",
        )
    if malformed_count:
        reason = (
            "Some evidence overlaps the question, but evidence data is "
            "missing or malformed; answer generation is not permitted."
        )
    else:
        reason = (
            "Some evidence overlaps the question, but coverage or retrieval "
            "strength is insufficient; answer generation is not permitted."
        )
    return "PARTIAL", reason


def _content_terms(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []

    terms: list[str] = []
    seen: set[str] = set()
    for raw_term in _TOKEN_PATTERN.findall(value.casefold()):
        term = _normalize_term(raw_term)
        if len(term) < 2 or term in _STOP_WORDS or term in seen:
            continue
        terms.append(term)
        seen.add(term)
    return terms


def _normalize_term(term: str) -> str:
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if (
        len(term) > 3
        and term.endswith("s")
        and not term.endswith(("ss", "us", "is"))
    ):
        return term[:-1]
    return term


def _read_similarity(
    chunk: Mapping[str, Any],
) -> tuple[float | None, Literal["valid", "missing", "malformed"]]:
    value = chunk.get("similarity")
    if value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "malformed"

    try:
        similarity = float(value)
    except OverflowError:
        return None, "malformed"
    if not isfinite(similarity) or not -1.000001 <= similarity <= 1.000001:
        return None, "malformed"
    return similarity, "valid"
