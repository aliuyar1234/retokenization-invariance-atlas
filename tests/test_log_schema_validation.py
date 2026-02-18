"""Phase 05 tests for JSONL schema-compliant logging."""

from __future__ import annotations

from pathlib import Path

from ria.logging.writer import validate_jsonl_file
from scripts.run_main import run_sweep


def test_run_main_produces_schema_valid_jsonl(tmp_path: Path) -> None:
    output_path = tmp_path / "main.jsonl"
    _, n_rows = run_sweep(
        model_id="mini-tokenizer",
        config_path="configs/tasks.yaml",
        output_path=output_path,
        task_ids=["boolq"],
        operators=["CLEAN", "O4"],
        canon_policies=["none", "full"],
        template_id="A",
        placement_seed_offset=0,
        max_examples_per_task=2,
        backend="dummy",
        data_mode="synthetic",
        schema_path="schemas/log_schema.json",
        strict_schema=True,
        run_id="phase05_test_run",
        quantization="none",
        cache_dir=None,
    )

    assert output_path.exists()
    assert n_rows > 0

    validated_rows, errors = validate_jsonl_file(output_path, "schemas/log_schema.json")
    assert validated_rows == n_rows
    assert not errors
