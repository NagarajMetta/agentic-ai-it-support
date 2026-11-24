"""Tests for knowledge-base validation without external services."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.validate_knowledge_base import (
    REQUIRED_CATEGORIES,
    validate_knowledge_base,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE = PROJECT_ROOT / "data" / "knowledge_base"
IT_CATEGORIES = {
    "password_reset",
    "vpn_support",
    "mfa_setup",
    "software_access",
}


def create_valid_knowledge_base(root: Path) -> Path:
    """Build a small, isolated but complete knowledge-base fixture."""
    for directory in ("it", "hr", "qa"):
        (root / directory).mkdir(parents=True, exist_ok=True)

    documents: list[dict[str, str]] = []
    categories = sorted(REQUIRED_CATEGORIES)
    for index, category in enumerate(categories):
        area = "it" if category in IT_CATEGORIES else "hr"
        relative_path = f"{area}/{category}.md"
        (root / relative_path).write_text(
            f"# {category}\n\nFictional fixture content.\n",
            encoding="utf-8",
        )
        documents.append(
            {
                "id": f"DOC-{index:02}",
                "path": relative_path,
                "category": category,
                "synthetic": "true",
            }
        )

    entries: list[dict[str, Any]] = []
    for index in range(45):
        category = categories[index % len(categories)]
        source = next(
            document["path"]
            for document in documents
            if document["category"] == category
        )
        entries.append(
            {
                "id": f"QA-{index:03}",
                "question": f"Fixture question {index}?",
                "answer": f"Fixture answer {index}.",
                "category": category,
                "source_document": source,
                "tags": ["simple_factual"],
            }
        )

    metadata = {
        "company": {"name": "Fictional Example"},
        "content_notice": "Synthetic test data.",
        "policy_assumptions": {},
        "documents": documents,
        "qa_file": "qa/entries.json",
        "required_categories": categories,
        "deliberate_knowledge_gaps": [],
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    (root / "qa" / "entries.json").write_text(
        json.dumps(entries),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def valid_root(tmp_path: Path) -> Path:
    """Return a temporary valid knowledge base for mutation tests."""
    return create_valid_knowledge_base(tmp_path / "knowledge_base")


def read_json(path: Path) -> Any:
    """Read JSON from a fixture file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write JSON to a fixture file."""
    path.write_text(json.dumps(value), encoding="utf-8")


def test_project_knowledge_base_passes_validation() -> None:
    assert validate_knowledge_base(KNOWLEDGE_BASE) == []


def test_valid_fixture_passes_validation(valid_root: Path) -> None:
    assert validate_knowledge_base(valid_root) == []


def test_missing_document_is_reported(valid_root: Path) -> None:
    (valid_root / "it" / "password_reset.md").unlink()

    errors = validate_knowledge_base(valid_root)

    assert any("Referenced document is missing" in error for error in errors)


def test_missing_required_metadata_is_reported(valid_root: Path) -> None:
    metadata_path = valid_root / "metadata.json"
    metadata = read_json(metadata_path)
    del metadata["content_notice"]
    write_json(metadata_path, metadata)

    errors = validate_knowledge_base(valid_root)

    assert any("content_notice" in error for error in errors)


def test_duplicate_qa_id_is_reported(valid_root: Path) -> None:
    qa_path = valid_root / "qa" / "entries.json"
    entries = read_json(qa_path)
    entries[1]["id"] = entries[0]["id"]
    write_json(qa_path, entries)

    errors = validate_knowledge_base(valid_root)

    assert any("Duplicate Q&A ID" in error for error in errors)


def test_minimum_entry_count_is_enforced(valid_root: Path) -> None:
    qa_path = valid_root / "qa" / "entries.json"
    entries = read_json(qa_path)
    write_json(qa_path, entries[:44])

    errors = validate_knowledge_base(valid_root)

    assert any("At least 45 Q&A entries" in error for error in errors)


def test_missing_category_coverage_is_reported(valid_root: Path) -> None:
    qa_path = valid_root / "qa" / "entries.json"
    entries = read_json(qa_path)
    entries = [
        entry for entry in entries if entry["category"] != "payroll"
    ]
    write_json(qa_path, entries)

    errors = validate_knowledge_base(valid_root)

    assert any("payroll" in error and "coverage" in error for error in errors)


@pytest.mark.parametrize("field", ["question", "answer"])
def test_empty_question_or_answer_is_reported(valid_root: Path, field: str) -> None:
    qa_path = valid_root / "qa" / "entries.json"
    entries = read_json(qa_path)
    entries[0][field] = "   "
    write_json(qa_path, entries)

    errors = validate_knowledge_base(valid_root)

    assert any(f"empty or invalid {field}" in error for error in errors)


def test_unlisted_source_reference_is_reported(valid_root: Path) -> None:
    qa_path = valid_root / "qa" / "entries.json"
    entries = read_json(qa_path)
    entries[0]["source_document"] = "it/not_in_manifest.md"
    write_json(qa_path, entries)

    errors = validate_knowledge_base(valid_root)

    assert any("unlisted source document" in error for error in errors)
