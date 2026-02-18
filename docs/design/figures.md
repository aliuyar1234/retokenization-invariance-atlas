# Figures (RIA v1.1) — Contracts & Claims

This document specifies the **exact outputs** each figure must contain, the **claim** it supports, and the **data sources** (tables/log keys) required to render it.

## Global requirements (all figures)
- Render targets: `figures/fig1.pdf` ... `figures/fig6.pdf` (and `figures/fig7.pdf` if enabled) and PNG copies.
- Each figure must include in a small footer: `run_id(s)` and the hash of `plans/analysis_plan.yaml`.
- Only **gated** (no-truncation + no semantics violation) examples may be included.
- Figure scripts must fail fast if required columns/keys are missing.
- Formula reference: for TD/LCS, bootstrap, and hotspot computations, follow `docs/design/pseudocode.md` (no-code) to avoid implementation drift.

---

## Fig 1 (Signature, Primary): Retokenization Sensitivity Curves
**Claim it carries:** Tokenization divergence **TD_LCS_scope** predicts decision instability (flip-rate) and confidence erosion.

**Data inputs:**
- Primary: `tables/main_results.csv` (aggregates) and `tables/per_example.parquet` (or equivalent) containing per-example:
  - `td_lcs_scope`, `flip`, `abs_delta_margin`, `operator_family`, `model_id`, `task_id`

**Layout contract:**
- Panels: 2×3 grid (rows=models, cols=tasks).
- X-axis: binned TD (10 equal-width bins on [0,1]); show bin centers.
- Y-axis left: flip-rate (0..1).
- Y-axis right: mean |Δmargin| (secondary axis) **or** separate line style in same axis.
- Lines: operator families (quotes, dashes, whitespace_inject, wrap). Optional dashed line for stress-test family.
- Error bars: bootstrap CI for flip-rate per bin (optional; if too busy, show shaded CI band).

**Acceptance checks:**
- Includes only CORE_OPS families for primary lines.
- Provides legend mapping families and a note defining TD.

---

## Fig 2 (Primary): Method Diagram — Audit + Mitigation + Gates
**Claim it carries:** The protocol is deterministic, scope-safe, and gated against truncation/semantic drift.

**Data inputs:** none (diagram), but must reflect spec v1.1.

**Must show (boxes/arrows):**
1) Dataset slice selection
2) Variant generation (clean, O1–O6, canon variants)
3) **Semantics gate:** semcanon equality
4) **No-truncation gate:** paired drop
5) Deterministic scoring (option logprob)
6) Metrics (RIS/Flip/TD/Margin)
7) Canonicalization (canon_min/full) + no-harm branch
8) Outputs (tables, figures, drop logs)

**Acceptance checks:**
- Diagram explicitly labels paired design and the “drop example if any variant would truncate”.

---

## Fig 3 (Primary): RIS Atlas Heatmap + Recoverability Overlay
**Claim it carries:** Everyday operators cause measurable drops, and canonicalization recovers a non-zero fraction without harming clean inputs.

**Data inputs:** `tables/main_results.csv` with:
- `delta_acc_pp`, `ris`, `flip_rate`, `recoverability_full`, `recoverability_min`, `no_harm_delta_acc_full/min`
- Dimensions: `model_id`, `task_id`, `operator_name` and `operator_family`

**Layout contract:**
- Two heatmaps (one per model) or a facet grid.
- Rows: O1–O6 (in fixed order); columns: tasks.
- Cell color: RIS or ΔAcc_pp (choose one; prefer ΔAcc_pp for interpretability, with RIS annotated).
- Overlay marker (or small side bar) for Recoverability (canon_full).
- Include a callout box reporting no-harm ΔAcc(clean→canon(clean)) for the chosen main canon policy.

**Acceptance checks:**
- Explicitly labels that operators are scope-only (question/passage only).

---

## Fig 4 (Secondary): Ablation Matrix (Template + Placement + Length + Scoring)
**Claim it carries:** The atlas is not an artifact of template choice or random placement; key patterns survive evaluation choices.

**Data inputs:** `tables/ablations.csv` containing:
- Template dependence: `spearman_rank_A_vs_B` for operator ranks (per model/task)
- Placement robustness: `range_ris`, `range_flip` for O4/O5 seeds (per model/task)
- Length stratification: `delta_acc_pp_by_length_quartile` or similar (from offline analysis)
- Scoring swap: rank correlation logprob vs greedy (subset)

**Layout contract:**
- Multi-panel figure or a matrix with subpanels labeled:
  - (A) Template rank stability
  - (B) Placement seed ranges
  - (C) Length quartiles
  - (D) Scoring swap

**Acceptance checks:**
- Each subpanel includes the pass threshold used in gates.md.

---

## Fig 5 (Secondary): Char-edits vs TD (Explanatory)
**Claim it carries:** Token divergence (TD) is the relevant explanatory variable; raw character edit rate under-explains flips.

**Data inputs:** per-example table with:
- `char_edit_rate_scope`, `td_lcs_scope`, `flip`, `abs_delta_margin`

**Layout contract:**
- Panel A: scatter/hexbin char_edit_rate vs TD.
- Panel B: TD vs flip probability (binned) **or** TD vs |Δmargin| (binned).
- Include Spearman correlations on plot.

**Acceptance checks:**
- Uses scope-based measures (not full prompt) to avoid conflating template wrappers.

---

## Fig 6 (Secondary): Qualitative Failure + Repair Gallery
**Claim it carries:** The phenomenon is tangible: minimal formatting changes flip decisions; canonicalization often repairs.

**Data inputs:** `outputs/runs/*/*.jsonl` (or extracted parquet) plus prompt text storage policy.

**Must include (per case):**
- clean vs pert vs canon (rendered with visible diffs)
- predicted label and gold
- margin values and TD
- scaffold hashes: `options_block_sha256` and `answer_marker_sha256`

**Case selection rule (deterministic):**
- For each task, pick the first 2 examples (by example_id sort) where `correct_clean==True`, `correct_pert==False`, and `correct_canon==True` for at least one model.

**Acceptance checks:**
- No case may have `was_truncated=True` or `semantics_violation=True`.

---

## Fig 7 (Optional, Secondary): Boundary Hotspot Map (“Where it breaks”)
**Claim it carries:** Instability concentrates in specific scope position regions; event location matters beyond event count.

**Data inputs:** per-example logs with:
- `event_hist_20`, `flip`, `operator_family`, `task_id`, `model_id`

**Definition:**
- For each bin b, compute `flip_rate_given_event_in_bin = mean(flip | event_hist_20[b] > 0)`.

**Layout contract:**
- Heatmap per (model,task) with x=bins 0..19, y=operator_family, cell=flip_rate_given_event.
- Optionally add a small line showing `P(event_in_bin)` to contextualize sparsity.

**Acceptance checks:**
- Must state that hotspot uses **logged event bins** and requires zero extra inference.
