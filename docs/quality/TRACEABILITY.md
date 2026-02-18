# TRACEABILITY — Spec v1.1 Requirements → Implementation Locations

This is the authoritative mapping from **RIA SPEC v1.1** requirements to concrete implementation locations and mechanical checks.

Formula authority (no-code): `docs/design/pseudocode.md` specifies the exact pseudocode for hashing/seeding, TD/LCS, bootstrap, Spearman rank stability, and gate computations. Codex should treat those formulas as normative to avoid drift.

## Legend
- **Req ID:** requirement from spec v1.1 (A–H) or gate (G1–G15).
- **Where (must exist):** expected repo paths/modules.
- **Mechanical check:** how it is verified (tests/commands/gates).

---

## A) Truncation / context-length confound (No-Truncation Policy)
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| A + G1 | Pre-check max token length over all variants and both models; paired drop if any variant would truncate; `max_seq_len=1024`, `safety_margin=32` | `ria/gating/truncation.py`; `scripts/make_slices.py`; `outputs/drops/truncation.jsonl` | `make slices` produces slices with 0 truncation; `make gates` checks G1 |
| A + G15 | Slice integrity + deterministic replacement after drops | `slices/*.json`; `slices/checksums.json` | rerun `make slices`; checksum stable |
| A (logging) | Log keys: `was_truncated`, `orig_prompt_len_tokens`, `kept_len_tokens`, `max_seq_len`, `safety_margin`, `trunc_suffix_sha256` | `schemas/log_schema.json`; `ria/logging/writer.py` | `make gates` checks schema + G11 |

## B) Semantics-preserving validation (semcanon)
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| B + G3 | `semcanon(scope)` per spec; assert invariance for all included examples; paired drop on violation | `ria/gating/semantics.py`; `scripts/make_slices.py`; `outputs/drops/semantics.jsonl` | `make slices` logs 0 violations in slices; `make gates` checks G3 |
| B (reporting) | Per-operator `violation_rate` computed from candidate stream | `scripts/make_tables.py` | `tables/quality.csv` (or in main_results) contains violation_rate |

## C) Template dependence ablation
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| C + G6 | Template-B defined for BoolQ and MCQ; subset run N=128; operator rank stability Spearman ρ | `ria/prompts/templates.py`; `scripts/run_ablations.py` | `make ablate_template_dependence` + `make gates` (G6) |

## D) Option-tokenization sanity + prompt integrity
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| D + G5 | Record token ids/lengths for " A".." D" per model; freeze metadata | `ria/integrity/option_tokens.py`; `outputs/metadata/<model>/option_tokens.json` | `make sanity` creates metadata; hash stable on rerun |
| D + G4 | Byte hashes for options-block and answer-marker are invariant | `ria/integrity/hashes.py`; log keys in schema | `make gates` (G4) |

## E) Multiple comparisons / primary endpoints pre-commit
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| E + G13 | `plans/analysis_plan.yaml` treated as normative; builders enforce primary/secondary separation | `plans/analysis_plan.yaml`; `ria/analysis/plan.py` (or equivalent) | `make tables` refuses out-of-plan primary outputs; `make gates` checks G13 |

## F) Random placement robustness
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| F + G7 | Multi-seed placement for O4/O5; compute ranges of RIS/Flip with thresholds | `scripts/run_ablations.py`; `tables/ablations.csv` | `make ablate_placement_robustness` + `make gates` (G7) |

## G) Canonicalization no-harm + over-normalization visibility
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| G + G8 | Evaluate `canon(clean)`; report ΔAcc and TD; choose main canon policy deterministically | `ria/ops/canonicalize.py`; `tables/mitigation.csv`; `scripts/make_tables.py` | `make ablate_canon_min_vs_full` + `make gates` (G8) |
| G + G9 | Recoverability computed and non-trivial for at least two families | `scripts/make_tables.py` | `make gates` (G9) |

## H) Optional hotspot map
| Req / Gate | What must be implemented | Where (must exist) | Mechanical check |
|---|---|---|---|
| H | Event histograms logged per operator; Fig7 computed from logs (no extra inference) | `ria/ops/*` event logging; `ria/hotspot/*` | `make figs` optionally renders `fig7.pdf` when enabled |

## Gate-to-command mapping (must exist)
| Gate | Must be checked by | Must output |
|---|---|---|
| G1–G5, G11–G15 | `make gates` | `outputs/gates/report.md` with pass/fail per gate |
| G6 | `make ablate_template_dependence` then `make gates` | `outputs/tables/ablations.csv` includes template ρ |
| G7 | `make ablate_placement_robustness` then `make gates` | ranges of RIS/Flip |
| G8 | `make ablate_canon_min_vs_full` then `make gates` | no-harm CIs + selected policy |

