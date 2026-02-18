# COMMANDS — Required Make targets (RIA v1.1)

This document defines what the final repo’s **Make targets** must do. Codex will implement; this file is the behavior contract.

## Global rules (all targets)
- Deterministic for fixed seeds and configs.
- Write outputs under `outputs/` and figures under `figures/`.
- If a target depends on gates, it must fail fast with a clear message.

---

## Core targets

### `make sanity`
- Runs a tiny smoke of the pipeline (e.g., 16 examples per task, Model A only) and writes:
  - `outputs/runs/sanity/*.jsonl`
  - `outputs/metadata/<model>/option_tokens.json`
- Must validate JSONL rows against `schemas/log_schema.json` (at least in strict mode or via a follow-up check).

### `make slices`
- Produces deterministic slices that pass semantics and no-truncation gates:
  - `slices/boolq.json`, `slices/arc_challenge.json`, `slices/mmlu_subset.json`, `slices/checksums.json`
- Writes drop logs:
  - `outputs/drops/truncation.jsonl`, `outputs/drops/semantics.jsonl`, and `outputs/drops/preselect.jsonl`

### `make run_modelA_main`
- Runs the full main sweep for Model A on all tasks and writes:
  - `outputs/runs/modelA/main.jsonl`
- Must include variants: CLEAN, O1..O6, canon_full(CLEAN), canon_full(O1..O6).

### `make run_modelB_main`
- Same as run_modelA_main but for Model B:
  - `outputs/runs/modelB/main.jsonl`

### `make ablate_template_dependence`
- Runs Ablation C (Template dependence) and writes:
  - `outputs/runs/ablations/template_dependence.jsonl`

### `make ablate_placement_robustness`
- Runs Ablation F (placement seed robustness) and writes:
  - `outputs/runs/ablations/placement_robustness.jsonl`

### `make ablate_canon_min_vs_full`
- Runs Ablation G (canon_min vs canon_full) and writes:
  - `outputs/runs/ablations/canon_compare.jsonl`

### `make tables`
- Aggregates JSONL runs to tables + bootstrap CIs and writes:
  - `outputs/tables/per_example.parquet`
  - `outputs/tables/main_results.csv`
  - `outputs/tables/mitigation.csv`
  - `outputs/tables/ablations.csv`
  - `outputs/stats/bootstrap.npz` (or equivalent)
- Must enforce `plans/analysis_plan.yaml` for primary outputs.

### `make figs`
- Renders Fig1–Fig6 (and Fig7 optional) from logs/tables to:
  - `figures/fig1.pdf` … `figures/fig6.pdf` (+ fig7)
- Must fail if input tables are missing required columns.

### `make gates`
- Evaluates G1–G15 (see `docs/design/gates.md`) and writes:
  - `outputs/gates/report.md`
- Must exit non-zero if any gate fails.

### `make all`
- Runs in this order:
  1) sanity
  2) slices
  3) run_modelA_main
  4) run_modelB_main
  5) required ablations
  6) tables
  7) figs
  8) gates

---

## Quality targets (Phase 09)

### `make test`
- Runs unit tests.

### `make lint`
- Runs ruff/black/mypy (or configured equivalents).

### `make smoke_ci`
- Runs a minimal fast path suitable for CI (<15 minutes) using tiny slices/configs.

### `make paper_assets`
- Generates LaTeX tables from CSVs and copies/links figures into `paper/`.

---

## Output layout invariants
- No output file should be written outside `outputs/`, `figures/`, or `paper/`.
- Artifacts must be stable-named to support paper scripts.

