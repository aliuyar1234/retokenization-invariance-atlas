"""Smoke tests for gates_runner."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ria.analysis.gates_runner import run_all_gates, write_report
from ria.integrity.hashes import sha256_sorted_example_ids
from scripts.run_main import run_sweep


def test_gates_runner_smoke(tmp_path: Path, monkeypatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "configs" / "tasks.yaml"
    schema_path = repo_root / "schemas" / "log_schema.json"
    monkeypatch.chdir(tmp_path)

    output_main = tmp_path / "outputs" / "runs" / "modelA" / "main.jsonl"
    output_main.parent.mkdir(parents=True, exist_ok=True)
    run_sweep(
        model_id="modelA",
        config_path=str(config_path),
        output_path=output_main,
        task_ids=["boolq"],
        operators=["CLEAN", "O1", "O2", "O3", "O4", "O5", "O6"],
        canon_policies=["none", "full"],
        template_id="A",
        placement_seed_offset=0,
        max_examples_per_task=1,
        backend="dummy",
        data_mode="synthetic",
        schema_path=str(schema_path),
        strict_schema=True,
        run_id="smoke_main",
        quantization="none",
        cache_dir=None,
        resume=False,
    )

    rows = [json.loads(line) for line in output_main.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows

    _write_template_ablation(tmp_path, rows)
    _write_placement_ablation(tmp_path, rows)
    _write_canon_ablation(tmp_path, rows)
    _write_minimal_plan(tmp_path)
    _write_minimal_tables(tmp_path)
    _write_minimal_slices(tmp_path, rows)
    _write_minimal_figs(tmp_path)

    payload = run_all_gates(
        config_path=str(config_path),
        schema_path=str(schema_path),
        analysis_plan_path=str(tmp_path / "plans" / "analysis_plan.yaml"),
        main_root=str(tmp_path / "outputs" / "runs"),
        ablations_root=str(tmp_path / "outputs" / "runs" / "ablations"),
        tables_dir=str(tmp_path / "outputs" / "tables"),
        figures_dir=str(tmp_path / "figures"),
        slices_dir=str(tmp_path / "slices"),
        gates_dir=str(tmp_path / "outputs" / "gates"),
        run_replay=False,
    )
    gate_ids = [row["gate_id"] for row in payload["gates"]]
    assert len(gate_ids) == 15
    assert gate_ids[0] == "G1"
    assert gate_ids[-1] == "G15"

    report = write_report(payload, tmp_path / "outputs" / "gates" / "report.md")
    text = report.read_text(encoding="utf-8")
    assert "Gate Report" in text
    assert "G1" in text


def _write_template_ablation(root: Path, rows: list[dict]) -> None:
    out = root / "outputs" / "runs" / "ablations" / "template_dependence.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [r for r in rows if r["canon_policy"] == "none"]
    templ_b = []
    for row in keep:
        row_b = dict(row)
        row_b["template_id"] = "B"
        row_b["run_id"] = "smoke_template_b"
        templ_b.append(row_b)
    all_rows = keep + templ_b
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
    )


def _write_placement_ablation(root: Path, rows: list[dict]) -> None:
    out = root / "outputs" / "runs" / "ablations" / "placement_robustness.jsonl"
    keep = [r for r in rows if r["canon_policy"] == "none" and r["operator_name"] in {"O4", "O5"}]
    all_rows: list[dict] = []
    for row in keep:
        for seed in [0, 1, 2, 3]:
            copied = dict(row)
            copied["placement_seed_offset"] = seed
            copied["run_id"] = f"smoke_place_s{seed}"
            all_rows.append(copied)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
    )


def _write_canon_ablation(root: Path, rows: list[dict]) -> None:
    out = root / "outputs" / "runs" / "ablations" / "canon_compare.jsonl"
    all_rows = []
    for row in rows:
        all_rows.append(dict(row))
        if row["canon_policy"] == "full":
            copied = dict(row)
            copied["canon_policy"] = "min"
            copied["run_id"] = "smoke_canon_min"
            all_rows.append(copied)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
    )


def _write_minimal_plan(root: Path) -> None:
    plan = root / "plans" / "analysis_plan.yaml"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(
        "\n".join(
            [
                "version: 1.1",
                "primary:",
                "  models: [modelA]",
                "  tasks: [boolq]",
                "  operators_core: [O1, O2, O3, O4, O5, O6]",
                "  metrics: [acc_clean]",
                "secondary:",
                "  metrics: []",
                "exploratory:",
                "  fdr_cell_flags:",
                "    method: BH",
                "    q: 0.10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_minimal_tables(root: Path) -> None:
    tables = root / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"model_id": "modelA", "task_id": "boolq", "operator_name": "O1", "acc_clean": 1.0}]
    ).to_csv(tables / "main_results.csv", index=False)


def _write_minimal_slices(root: Path, rows: list[dict]) -> None:
    slices = root / "slices"
    slices.mkdir(parents=True, exist_ok=True)
    clean = next(r for r in rows if r["operator_name"] == "CLEAN" and r["canon_policy"] == "none")
    slice_rows = [
        {
            "dataset_index": 0,
            "example_id": clean["example_id"],
            "subject": None,
            "gold_label": clean["gold_label"],
        }
    ]
    (slices / "boolq.json").write_text(json.dumps(slice_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checksum = sha256_sorted_example_ids([clean["example_id"]])
    payload = {
        "global_seed": 20260217,
        "max_seq_len": 1024,
        "model_ids": ["modelA"],
        "safety_margin": 32,
        "tasks": {
            "boolq": {
                "n_selected": 1,
                "sha256_sorted_example_ids": checksum,
            }
        },
    }
    (slices / "checksums.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_minimal_figs(root: Path) -> None:
    figs = root / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for i in range(1, 7):
        (figs / f"fig{i}.pdf").write_bytes(b"%PDF-1.4\n% smoke\n")
