"""Validate the structure and cross-references of the synthetic knowledge base."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any


MINIMUM_QA_ENTRIES = 45
REQUIRED_CATEGORIES = {
    "password_reset",
    "vpn_support",
    "mfa_setup",
    "software_access",
    "leave_policy",
    "work_from_home",
    "reimbursement",
    "onboarding",
    "payroll",
    "employee_benefits",
}
REQUIRED_METADATA_FIELDS = {
    "company",
    "content_notice",
    "policy_assumptions",
    "documents",
    "qa_file",
    "required_categories",
    "deliberate_knowledge_gaps",
}
REQUIRED_QA_FIELDS = {
    "id",
    "question",
    "answer",
    "category",
    "source_document",
    "tags",
}


def _load_json(path: Path, label: str, errors: list[str]) -> Any | None:
    """Load JSON and add a readable validation error instead of raising."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"Cannot read {label} at {path}: {error}")
        return None


def _safe_path(root: Path, relative_path: str) -> Path | None:
    """Resolve a knowledge-base path while rejecting paths outside its root."""
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root.resolve()):
        return None
    return candidate


def validate_knowledge_base(root: Path) -> list[str]:
    """Return all validation errors found under a knowledge-base directory.

    Args:
        root: The ``data/knowledge_base`` directory to validate.

    Returns:
        A list of human-readable errors. An empty list means validation passed.
    """
    errors: list[str] = []
    root = root.resolve()

    for directory in ("it", "hr", "qa"):
        if not (root / directory).is_dir():
            errors.append(f"Required directory is missing: {directory}/")

    metadata_path = root / "metadata.json"
    if not metadata_path.is_file():
        errors.append("Required metadata file is missing: metadata.json")
        return errors

    metadata = _load_json(metadata_path, "metadata", errors)
    if not isinstance(metadata, dict):
        errors.append("metadata.json must contain a JSON object.")
        return errors

    missing_metadata = sorted(REQUIRED_METADATA_FIELDS - metadata.keys())
    if missing_metadata:
        errors.append(
            "metadata.json is missing required fields: "
            + ", ".join(missing_metadata)
        )

    required_categories = metadata.get("required_categories")
    if not isinstance(required_categories, list) or not all(
        isinstance(category, str) for category in required_categories
    ):
        errors.append("metadata.required_categories must be a list of strings.")
        required_categories = []
    elif set(required_categories) != REQUIRED_CATEGORIES:
        errors.append(
            "metadata.required_categories must list exactly the supported "
            "knowledge-base categories."
        )

    documents = metadata.get("documents")
    document_paths: set[str] = set()
    if not isinstance(documents, list):
        errors.append("metadata.documents must be a list.")
        documents = []

    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            errors.append(f"metadata.documents[{index}] must be an object.")
            continue
        path_value = document.get("path")
        if not isinstance(path_value, str) or not path_value.strip():
            errors.append(f"metadata.documents[{index}] has no valid path.")
            continue
        document_paths.add(path_value)
        document_path = _safe_path(root, path_value)
        if document_path is None:
            errors.append(
                f"metadata.documents[{index}] references a path outside the "
                "knowledge-base directory."
            )
        elif not document_path.is_file():
            errors.append(f"Referenced document is missing: {path_value}")

    qa_file = metadata.get("qa_file")
    if not isinstance(qa_file, str) or not qa_file.strip():
        errors.append("metadata.qa_file must be a non-empty relative path.")
        return errors

    qa_path = _safe_path(root, qa_file)
    if qa_path is None:
        errors.append("metadata.qa_file must resolve inside the knowledge-base directory.")
        return errors
    if not qa_path.is_file():
        errors.append(f"Q&A file is missing: {qa_file}")
        return errors

    entries = _load_json(qa_path, "Q&A file", errors)
    if not isinstance(entries, list):
        errors.append("The Q&A file must contain a JSON array.")
        return errors
    if len(entries) < MINIMUM_QA_ENTRIES:
        errors.append(
            f"At least {MINIMUM_QA_ENTRIES} Q&A entries are required; "
            f"found {len(entries)}."
        )

    seen_ids: set[str] = set()
    covered_categories: set[str] = set()

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Q&A entry {index} must be a JSON object.")
            continue

        missing_fields = sorted(REQUIRED_QA_FIELDS - entry.keys())
        if missing_fields:
            errors.append(
                f"Q&A entry {index} is missing fields: {', '.join(missing_fields)}."
            )
            continue

        entry_id = entry["id"]
        if not isinstance(entry_id, str) or not entry_id.strip():
            errors.append(f"Q&A entry {index} has an empty or invalid ID.")
        elif entry_id in seen_ids:
            errors.append(f"Duplicate Q&A ID: {entry_id}")
        else:
            seen_ids.add(entry_id)

        for field in ("question", "answer"):
            value = entry[field]
            if not isinstance(value, str) or not value.strip():
                errors.append(f"Q&A entry {index} has an empty or invalid {field}.")

        category = entry["category"]
        if not isinstance(category, str) or category not in REQUIRED_CATEGORIES:
            errors.append(f"Q&A entry {index} has an unsupported category.")
        else:
            covered_categories.add(category)

        source_document = entry["source_document"]
        if (
            not isinstance(source_document, str)
            or source_document not in document_paths
        ):
            errors.append(
                f"Q&A entry {index} references an unlisted source document: "
                f"{source_document!r}"
            )
        else:
            source_path = _safe_path(root, source_document)
            if source_path is None or not source_path.is_file():
                errors.append(
                    f"Q&A entry {index} references a missing source document: "
                    f"{source_document}"
                )

        tags = entry["tags"]
        if not isinstance(tags, list) or not tags or not all(
            isinstance(tag, str) and tag.strip() for tag in tags
        ):
            errors.append(f"Q&A entry {index} must have one or more non-empty tags.")

    missing_categories = REQUIRED_CATEGORIES - covered_categories
    if missing_categories:
        errors.append(
            "Q&A category coverage is missing: "
            + ", ".join(sorted(missing_categories))
        )

    return errors


def main(argv: list[str] | None = None) -> int:
    """Run knowledge-base validation and return a process status code."""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=project_root / "data" / "knowledge_base",
        help="Knowledge-base directory (defaults to data/knowledge_base).",
    )
    args = parser.parse_args(argv)

    errors = validate_knowledge_base(args.root)
    if errors:
        print("Knowledge-base validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"Knowledge-base validation passed: {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
