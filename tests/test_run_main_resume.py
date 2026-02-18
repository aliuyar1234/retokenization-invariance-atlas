"""Resume-mode tests for scripts.run_main."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_main import run_sweep


def test_run_main_resume_skips_completed_rows(tmp_path: Path) -> None:
    output_path = tmp_path / "main.jsonl"
    progress_path = tmp_path / "main.progress.json"

    _, first_written = run_sweep(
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
        run_id="resume_test_run",
        quantization="none",
        cache_dir=None,
        resume=False,
        progress_path=progress_path,
        checkpoint_every=2,
    )
    assert first_written == 8
    first_lines = _line_count(output_path)
    assert first_lines == 8

    _, second_written = run_sweep(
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
        run_id=None,
        quantization="none",
        cache_dir=None,
        resume=True,
        progress_path=progress_path,
        checkpoint_every=2,
    )
    assert second_written == 0
    assert _line_count(output_path) == first_lines

    payload = json.loads(progress_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["rows_total_now"] == 8
    assert payload["rows_skipped_resume"] == 8


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)
