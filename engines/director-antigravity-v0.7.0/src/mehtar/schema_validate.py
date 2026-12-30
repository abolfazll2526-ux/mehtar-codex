"""JSON Schema (Draft 2020-12) validation helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


def load_schema(schema_path: Path) -> dict[str, Any]:
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_document(data: dict[str, Any], schema_path: Path) -> list[str]:
    """Validate a JSON-compatible mapping against a Draft 2020-12 schema.

    Returns a list of human-readable error strings (empty when valid).
    """
    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda err: list(err.absolute_path))
    formatted: list[str] = []
    for err in errors:
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        formatted.append(f"{path}: {err.message}")
    return formatted


def assert_valid_document(data: dict[str, Any], schema_path: Path) -> None:
    errors = validate_document(data, schema_path)
    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Schema validation failed against {schema_path.name}:\n  - {joined}")
