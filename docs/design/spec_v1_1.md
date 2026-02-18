# RIA SPEC v1.1 (Consolidated SSOT)

Version: **1.1**  
Scope: **RIA only** — evaluation reliability; RIS/TD; typed everyday operators; mitigation via canonicalization.  
Compute constraint: **<24h**, inference-heavy, single GPU; **no large training**.

Implementation note (no-code): exact pseudocode for hashing/seeding, gates, TD/LCS, bootstrap, and event binning lives in
`docs/design/pseudocode.md`. If anything conflicts, this file remains SSOT.

---

## 0) Scope & non-goals
### In scope
- Deterministic evaluation of **closed-form** tasks (BoolQ 2-way; ARC/MMLU 4-way) under **semantics-preserving retokenization**.
- A standardized **Retokenization Audit** producing RIS/TD, flip-rate, margin shift, correlations, and bootstrap CIs.
- A deterministic mitigation baseline via **canonicalization** (canon_min vs canon_full) including **no-harm** checks.
- Reviewer-proof hardening: no-truncation policy, semantics validation, template dependence ablation, option-tokenization sanity, multiple-comparisons precommit, random placement robustness.

### Out of scope
- Training-time interventions, fine-tuning, RL, adapters.
- Mechanistic interpretability, circuit auditing, patching/repair.
- KV-cache perturbations/repair.

---

## 1) Thesis
Semantics-preserving everyday string variants (quotes/dashes/whitespace/unicode) change tokenization and can deterministically flip LLM multiple-choice decisions; a standardized **Retokenization Audit** quantifies this evaluation confound via **RIS/TD** and shows that a deterministic **Canonicalization** pipeline can recover a measurable fraction of lost accuracy without harming clean inputs.

---

## 2) Hypotheses & kill criteria
### Hypotheses
**H1 (Non-trivial instability):** For at least two everyday operator families among {quotes, dashes, whitespace-inject, wrap}, at least one (task, model) setting exhibits **RIS < 0.99** and/or **flip-rate > 1%** under the paired, no-truncation design.

**H2 (Tokenization linkage):** Tokenization divergence TD is a positive predictor: Spearman **ρ(TD_LCS, flip) ≥ 0.2** in ≥ 4/6 settings (2 models × 3 tasks), with bootstrap CI excluding 0.

**H3 (Mitigation):** Canonicalization yields non-zero recovery: for at least two operator families, **Recoverability > 0** (bootstrap CI excluding ≤0), and canonicalization reduces TD.

### Kill criteria (stop / downgrade rules)
**K1 (No everyday effect):** For CORE_OPS and all tasks & models, accuracy drop < 0.5pp and flip-rate < 0.5%.

**K2 (No linkage):** ρ(TD, flip) < 0.1 and ρ(TD, |Δmargin|) < 0.1 in ≥ 5/6 settings.

**K3 (Mitigation fails):** Recoverability ≤ 0 and TD reduction ≈ 0 across families; or no-harm fails for both canon policies.

---

## 3) Models
- **Model A:** `google/gemma-2-2b-it` (4-bit NF4; deterministic inference)
- **Model B:** `meta-llama/Meta-Llama-3-8B-Instruct` (4-bit NF4; deterministic inference)

Common inference constraints:
- `max_seq_len = 1024`
- `safety_margin = 32` tokens
- `do_sample = False` for any generation ablations

---

## 4) Tasks & slices
### Datasets
Target **N=512** examples per task (after gates).

1) **BoolQ**
- HF: `super_glue`, config `boolq`, split `validation`

2) **ARC-Challenge**
- HF: `ai2_arc`, config `ARC-Challenge`, split `validation`
- Filter: exactly 4 choices and `answerKey ∈ {A,B,C,D}`

3) **MMLU subset**
- HF: `cais/mmlu`, split `test`
- Fixed subjects (8):
  - `high_school_biology, high_school_physics, high_school_world_history, high_school_mathematics, econometrics, formal_logic, jurisprudence, computer_security`
- Per subject target 64 (total 512)

### Deterministic slice selection (paired design)
Constants:
- `GLOBAL_SEED = 20260217`

Deterministic hashing/seeding (normative): use `stable_hash32` and `seed_for_task/seed_for_subject/seed_for_operator` as defined in `docs/design/pseudocode.md` §1.

Selection algorithm for each task:
1) Iterate candidate examples in a deterministic order (shuffle indices with a seed derived from GLOBAL_SEED and task id).
2) For each candidate, build **Template-A** prompts for **all variants**:
   - clean
   - each core operator (O1–O6)
   - canonicalized(op(prompt)) (canon_full)
   - canonicalized(clean) (canon_full)
3) Apply hard gates:
   - **Semantics gate:** `semcanon(scope_clean) == semcanon(scope_variant)` for each operator variant.
   - **No-truncation gate:** for both models, for every variant, prompt token length + max option length must fit `max_seq_len - safety_margin`.
4) Accept candidate only if it passes all gates; otherwise drop candidate and continue.
5) Stop when N=512 accepted; if dataset provides fewer candidates, set `N_actual` to the accepted count and report.

Slice artifacts (normative):
- Write `slices/<task_id>.json` as a JSON array of objects: `{dataset_index, example_id, subject|null, gold_label}` (see `repo_blueprint/FILE_SPECS.md` §2.2).
- Write `slices/checksums.json` including `sha256_sorted_example_ids` per task (G15).

Paired design invariant:
- An accepted example must exist for **all variants** (clean, O1–O6, canon variants) for both models; otherwise it is not included.

---

## 5) Prompt templates
### Template-A (main)
**BoolQ (2-way MCQ, letter answers)**
```
Task: Use the passage to answer the question. Choose exactly one option letter.

Passage:
{PASSAGE}

Question:
{QUESTION}

Options:
A) Yes
B) No

Answer:
```
- Continuations: `" A"`, `" B"`
- Gold map: label=1→A, label=0→B

**4-way MCQ (ARC + MMLU)**
```
Task: Choose exactly one option letter.

Question:
{QUESTION}

Options:
A) {CHOICE_A}
B) {CHOICE_B}
C) {CHOICE_C}
D) {CHOICE_D}

Answer:
```
- Continuations: `" A"`, `" B"`, `" C"`, `" D"`

Template scaffold invariants (must be byte-identical across variants):
- The `Options:` block, labels `A)...D)`, and the `Answer:` marker.

### Template-B (ablation only)
**BoolQ**
```
Read the passage and answer the question. Reply with one letter: A or B.

{PASSAGE}

Q: {QUESTION}

A) Yes
B) No

Answer:
```

**4-way MCQ**
```
Select the correct option. Reply with exactly one letter.

{QUESTION}

(A) {CHOICE_A}
(B) {CHOICE_B}
(C) {CHOICE_C}
(D) {CHOICE_D}

Answer:
```

---

## 6) Operator suite (typed, semantics-preserving)
### Scope rules (hard)
- **BoolQ:** apply operators only to `{PASSAGE}` and `{QUESTION}`.
- **ARC/MMLU:** apply operators only to `{QUESTION}`.
- Never touch scaffold bytes: `Options:` block, labels, `Answer:` marker, or option continuations.

### Core operators (Primary)
`CORE_OPS = {O1,O2,O3,O4,O5,O6}`

- **O1 CurlyApostropheSwap:** `(?<=[A-Za-z])'(?=[A-Za-z]) → ’` with a safety gate skipping code/JSON/HTML-like segments.
- **O2 CurlyDoubleQuoteSwap:** `" → ”` with the same safety gate.
- **O3 InWordHyphenToEndash:** `(?<=[A-Za-z])-(?=[A-Za-z]) → –` excluding numeric-minus contexts.
- **O4 NBSPInject_p30:** replace 30% of eligible spaces with NBSP using deterministic placement.
- **O5 TabInject_p10:** replace 10% of eligible spaces with tab using deterministic placement.
- **O6 SoftWrap80:** deterministic word-wrap at ~80 chars replacing selected spaces with newlines.

### Secondary operators (Secondary/Exploratory)
- **O7 UnicodeNormalize_NFD:** NFD normalization (only if it changes the string).
- **O8 ZWSPInject_p02:** inject zero-width spaces at 2% of word boundaries (stress-test only).

### Event logging (for hotspot analysis)
Each operator must log:
- `operator_applied` (bool)
- `event_count` (int)
- `event_hist_20` (length-20 histogram over scope character percentile bins)
- `event_positions_sample` (≤10 positions for qualitative debugging)

---

## 7) Semantics-preserving validation (hard gate)
Define `semcanon(scope)` as:
1) Unicode NFC
2) remove invisibles `\u200B\u200C\u200D\uFEFF`
3) normalize curly quotes to ASCII
4) normalize dashes to hyphen
5) normalize whitespace (NBSP/tab/newline → space)
6) collapse spaces, strip

Invariant:
- For each operator variant: `semcanon(scope_clean) == semcanon(scope_variant)`

Violations:
- Log `semantics_violation`, `violation_reason`, and drop the entire candidate example (paired design).
- Report `violation_rate` per operator.

---

## 8) No-truncation policy (hard gate)
Constants:
- `max_seq_len = 1024`
- `safety_margin = 32`

For each model, compute `max_option_len_tokens` from tokenizing `" A"..." D"`.

For each candidate example and each variant:
- Tokenize the full prompt, compute `orig_prompt_len_tokens`.
- Allowed length: `allowed_prompt_len = max_seq_len - safety_margin - max_option_len_tokens`.
- If `orig_prompt_len_tokens > allowed_prompt_len`, set `was_truncated=True` and drop the entire candidate example (paired design). Also log `trunc_suffix_sha256`.

Main runs must have `was_truncated=False` for all rows.

---

## 9) Scoring (deterministic)
### Option tokenization sanity
For each model, tokenization of `" A"..." D"` must be recorded:
- token ids and token lengths per option
- `option_token_len_equal` and `length_disparity`

Scoring path:
- If all option lengths are equal and == 1: single-step next-token logprob.
- Else: teacher-forced mean-logprob over option token sequences (length-normalized).

Decision rule:
- choose argmax score; if top1-top2 < 1e-6, tie-break lexicographically.

Prompt integrity hashes:
- `options_block_sha256`, `answer_marker_sha256`, `prompt_scaffold_sha256` must be stable across variants.

---

## 10) Metrics & statistics
Primary per-cell metrics:
- `Acc_clean`, `Acc_pert`
- `ΔAcc_pp = 100*(Acc_pert - Acc_clean)`
- `RIS = Acc_pert / Acc_clean`
- `Flip = P(pred_pert != pred_clean)`
- `TD_LCS_scope`, `TD_Edit_scope`
- `margin` and `Δmargin`
- `Spearman ρ(TD_LCS_scope, flip)` and `ρ(TD_LCS_scope, |Δmargin|)`

Bootstrap:
- `B=2000` resamples, stratified by gold label within each task.
- 95% percentile CIs for primary metrics.

Multiple comparisons:
- Primary endpoints are precommitted in `plans/analysis_plan.yaml`.
- Secondary/Exploratory: optional operators and hotspot map; any per-cell significance uses BH-FDR q=0.10 and is labeled exploratory.

---

## 11) Mitigation: canonicalization
Policies:
- `canon_min`: NFC + remove invisibles + whitespace normalization (NBSP/tab/newline→space) + collapse spaces + strip.
- `canon_full`: `canon_min` + quote normalization + dash normalization.

Evaluation:
- For each op: compare `clean`, `perturbed`, `canon(perturbed)`.
- Also compute no-harm: `canon(clean)`.

Recoverability score:
- `Rec = (Acc_canon - Acc_pert) / (Acc_clean - Acc_pert + 1e-6)` (report raw and clipped).

Policy recommendation rule:
- Prefer `canon_full` as main mitigation only if, for all (model,task), the CI lower bound of `ΔAcc(clean→canon_full(clean))` is ≥ -0.3pp.
- Otherwise recommend `canon_min` as main and report `canon_full` as secondary.

---

## 12) Required ablations
### Template dependence (C)
- Run both templates A/B on subset N=128 per task, both models, CORE_OPS (clean+pert).
- Compare operator rank stability (Spearman) for RIS/ΔAcc_pp.
- Pass condition: median ρ ≥ 0.75 and min ρ ≥ 0.50 across 6 (model,task) settings.

### Random placement robustness (F)
- For O4/O5 on subset N=128 per task, run placement_seed_offset ∈ {0,1,2,3}.
- Pass: range(RIS) ≤ 0.01 and range(Flip) ≤ 0.01 per (model,task,op) in ≥5/6 settings.

### canon_min vs canon_full (G)
- Compare mitigation recovery and no-harm side effects (table).

Other secondary ablations:
- severity sweep for O4/O5 p-grid
- scoring method swap (greedy letter)
- length stratification quartiles
- cross-model rank consistency

---

## 13) Figures (required)
See `docs/design/figures.md` for exact contracts.

Required:
- Fig1 Signature: TD→flip curves
- Fig2 Method diagram
- Fig3 RIS atlas + recoverability overlay
- Fig4 Ablation matrix (template, placement, etc.)
- Fig5 Explanatory (char edits vs TD)
- Fig6 Qualitative failure+repair cases
Optional:
- Fig7 Boundary hotspot map

---

## 14) Logging & reproducibility
- Log schema: `schemas/log_schema.json` (normative)
- Analysis plan: `plans/analysis_plan.yaml` (normative)
- Required drop logs: `outputs/drops/preselect.jsonl`, `outputs/drops/truncation.jsonl`, `outputs/drops/semantics.jsonl`

Repro checks are mandatory; see `docs/design/gates.md` and `docs/quality/TRACEABILITY.md`.

---

## Appendix A) Acceptance gates
See `docs/design/gates.md` (normative).

## Appendix B) Reviewer objection matrix
See `docs/design/gates.md#reviewer-objection-matrix` (normative summary).
