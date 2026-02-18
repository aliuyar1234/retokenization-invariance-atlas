"""Schema-aware JSONL writer utilities for RIA runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator

DEFAULT_SCHEMA_PATH = Path("schemas/log_schema.json")


def load_log_schema(schema_path: str | Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Load the normative JSON schema for run rows."""
    path = Path(schema_path)
    return json.loads(path.read_text(encoding="utf-8"))


def required_log_keys(schema: Mapping[str, Any]) -> set[str]:
    """Return required keys from the log schema."""
    return {str(key) for key in schema.get("required", [])}


def schema_property_keys(schema: Mapping[str, Any]) -> set[str]:
    """Return declared property keys from the log schema."""
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        return set()
    return {str(key) for key in properties.keys()}


def assemble_log_row(
    row_fields: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one row and assert schema-required key presence."""
    schema_obj: Mapping[str, Any] = schema if schema is not None else load_log_schema()
    row = dict(row_fields)

    required = required_log_keys(schema_obj)
    missing = sorted(required - set(row.keys()))
    if missing:
        raise ValueError(f"Missing required log keys: {', '.join(missing)}")

    declared = schema_property_keys(schema_obj)
    if declared:
        extras = sorted(set(row.keys()) - declared)
        if extras:
            raise ValueError(f"Unexpected log keys: {', '.join(extras)}")
    return row


def validate_log_row(row: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
    """Validate one row against the JSON schema."""
    validator = Draft202012Validator(schema)
    _validate_with_validator(row=row, validator=validator)


class JsonlLogWriter:
    """JSONL writer with optional strict schema validation."""

    def __init__(
        self,
        output_path: str | Path,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
        strict: bool = True,
        append: bool = False,
        flush_each_write: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.strict = strict
        self.flush_each_write = flush_each_write
        self._schema = load_log_schema(schema_path)
        self._validator = Draft202012Validator(self._schema) if strict else None
        mode = "a" if append else "w"
        self._handle = self.output_path.open(
            mode,
            encoding="utf-8",
            newline="\n",
            buffering=1,
        )

    @property
    def schema(self) -> dict[str, Any]:
        return self._schema

    def write(self, row_fields: Mapping[str, Any]) -> dict[str, Any]:
        """Assemble, validate, and append one row."""
        row = assemble_log_row(row_fields=row_fields, schema=self._schema)
        if self.strict and self._validator is not None:
            _validate_with_validator(row=row, validator=self._validator)
        self._handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        if self.flush_each_write:
            self._handle.flush()
        return row

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JsonlLogWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def validate_jsonl_file(
    path: str | Path,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> tuple[int, list[str]]:
    """Validate every row in an on-disk JSONL file and return (n_rows, errors)."""
    schema = load_log_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors: list[str] = []
    rows = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            rows += 1
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON ({exc})")
                continue

            for error in validator.iter_errors(row):
                err_path = ".".join(str(part) for part in error.path)
                if err_path:
                    errors.append(f"line {line_number}: {err_path}: {error.message}")
                else:
                    errors.append(f"line {line_number}: {error.message}")
    return rows, errors


def _validate_with_validator(
    *,
    row: Mapping[str, Any],
    validator: Draft202012Validator,
) -> None:
    errors = sorted(validator.iter_errors(dict(row)), key=lambda err: list(err.path))
    if not errors:
        return
    lines = []
    for error in errors[:8]:
        path = ".".join(str(part) for part in error.path)
        if path:
            lines.append(f"{path}: {error.message}")
        else:
            lines.append(error.message)
    raise ValueError("Row failed schema validation: " + "; ".join(lines))
