# Acceptance Gates (RIA v1.1) — Pass/Fail

These gates are **mandatory** to pass before paper writing. Each gate must be machine-checkable (e.g., via `make gates`) and must fail with actionable messages.

---

## Gates (G1–G15)
**G1 No-Truncation**
- Pass: `was_truncated == false` for **100%** of rows in main runs.

**G2 Paired Coverage**
- Pass: For each `(task_id, example_id, model_id, template_id)`, the full required variant set exists:
  - `CLEAN` + `O1..O6` + `canon_full(CLEAN)` + `canon_full(O1..O6)` (and any policy-specific required variants for ablations).

**G3 Semantics Invariance**
- Pass: `semantics_violation == false` for **100%** of rows in main runs.

**G4 Scaffold Integrity**
- Pass: Within each `(task_id, template_id, model_id)`, `options_block_sha256` and `answer_marker_sha256` are identical across all variants.

**G5 Option Tokenization Metadata Frozen**
- Pass: `metadata/<model>/option_tokens.json` exists, is schema-valid, and its file hash is stable across reruns.

**G6 Template Invariance (Ablation C)**
- Pass: For operator rank stability (Template A vs B), Spearman ρ satisfies:
  - median across the 6 `(2 models × 3 tasks)` settings: **ρ ≥ 0.75**
  - minimum across settings: **ρ ≥ 0.50**

**G7 Placement Robustness (Ablation F)**
- Pass: For `O4` and `O5` with placement_seed_offset ∈ {0,1,2,3} on the specified subset:
  - `max(RIS) - min(RIS) ≤ 0.01` AND `max(Flip) - min(Flip) ≤ 0.01` per `(model,task,op)` in ≥ **5/6** settings.
- If fail: O4/O5 magnitude claims must be downgraded (only direction + uncertainty) and the failure must be reported.

**Clarification (normative):** “5/6 settings” is computed **per operator** over the 6 `(2 models × 3 tasks)` combos. There are 12 (model,task,op) cells total across O4/O5.

**G8 Canonicalization No-Harm (Policy Selection)**
- Pass (for the selected main canon policy): in every `(model,task)` pair, the 95% bootstrap CI lower bound of `ΔAcc(clean→canon(clean))` is **≥ -0.3pp**.

**G9 Mitigation Usefulness**
- Pass: For at least **two** operator families, Recoverability > 0 with a bootstrap CI not entirely ≤ 0, for at least one model.

**G10 Mechanism Link**
- Pass: In ≥ **4/6** settings, Spearman `ρ(TD_LCS_scope, flip)` is **≥ 0.2** with bootstrap CI excluding 0.

**G11 Logging Completeness**
- Pass: Every main-run JSONL row validates against `schemas/log_schema.json` (required keys present; correct types; `event_hist_20` length 20).

**G12 Determinism Replay**
- Pass: A fixed replay subset (≥100 rows) rerun produces identical `pred_label` and option scores within tolerance (max abs diff ≤ 1e-5), or a documented quantization tolerance with identical ranks.

**Clarification (normative):** replay subset is chosen deterministically by sorting main-run rows by `(task_id, example_id, model_id, template_id, operator_name, canon_policy, placement_seed_offset)` and taking the first 100 (ADR 0012; pseudocode §19).

**G13 Analysis Plan Enforcement**
- Pass: Table/figure builders refuse to produce “primary” outputs if they reference operators/tasks/metrics not listed under `primary` in `plans/analysis_plan.yaml`.

**G14 Figure Regeneration**
- Pass: `make figs` regenerates Fig1–Fig6 (and Fig7 if enabled) from logs/tables with no manual steps; outputs have stable file naming and include run_id + plan hash.

**G15 Slice Integrity**
- Pass: `slices/<task>.json` (selected indices) and a checksum exist; reruns reproduce identical slices for the same GLOBAL_SEED and gates.

---

## Reviewer objection matrix (summary)
This matrix is a compact summary; the full defenses and the exact check locations are in `docs/quality/TRACEABILITY.md`.

| Objection | Defense artifact | Pass threshold |
|---|---|---|
| Truncation confounds results | No-truncation gate + truncation logs | G1 |
| Semantics not preserved | semcanon invariant + violation drops | G3 |
| Template dependence | Template-B ablation rank stability | G6 |
| Option tokenization bias | option token metadata + scoring fallback | G5 |
| Random placement noise | multi-seed placement ablation | G7 |
| Canon harms clean | canon(clean) no-harm + policy selection | G8 |
| Multiple comparisons | precommitted analysis_plan + enforcement | G13 |
| Non-reproducibility | deterministic replay + schema validation | G11,G12 |

