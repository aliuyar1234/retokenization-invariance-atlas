# FILE_SPECS — Final Repo Blueprint (RIA v1.1)

This document specifies what each key file **must contain**, including IO contracts, edge cases, and required log keys.

> No-code note: this describes behavior and contracts; it is not an implementation.

---

## 1) Normative artifacts (SSOT)

### 1.1 `plans/analysis_plan.yaml`
- Role: pre-committed primary/secondary/exploratory endpoints.
- Must be loaded by:
  - table builders
  - figure builders
  - gate runner
- Enforcement rule: primary outputs must only use models/tasks/operators/metrics listed under `primary`.

### 1.2 `schemas/log_schema.json`
- Role: normative JSONL schema for every emitted row.
- Gate rule: any JSONL row that fails schema validation is a hard failure (G11).

---

## 2) Data loading + normalized example format

### 2.0 Determinism primitives (must not drift)
**Stable hash (normative):** implement `stable_hash32(s)` exactly as in `docs/design/pseudocode.md` §1.1.

**Why reviewer-proof:** any drift in hashing breaks slice determinism (G15) and placement robustness (G7).

### 2.1 `ria/data/loaders.py`
**Purpose:** Load HF datasets and yield a normalized example record.

**Must contain:**
- Dataset identifiers and split choices exactly per SSOT.
- Deterministic filtering:
  - ARC: exactly 4 choices; `answerKey` in A–D.
  - MMLU: only the fixed subject list.
- Normalized example fields:
  - `example_id` (string, stable)
  - `task_id` (string)
  - `passage` (string or null)
  - `question` (string)
  - `choices` (list of 4 strings or null)
  - `gold_label` ("A"/"B"/"C"/"D")
  - `subject` (string or null)

**Edge cases (must handle deterministically):**
- Missing fields -> drop with a reason log.
- Non-ASCII text -> keep (operators + semcanon handle it).

### 2.2 Slice files (`slices/*.json`) and checksums (`slices/checksums.json`)
**Purpose:** freeze the exact evaluated subset after applying hard gates (semantics + no-truncation) with paired design.

**Must contain (normative JSON format):**
- Each task slice is a JSON array of objects:
  - `dataset_index` (int)
  - `example_id` (string; see `docs/design/pseudocode.md` §2.2)
  - `subject` (string|null)
  - `gold_label` ("A"/"B"/"C"/"D")

**Hard rule:** slice objects must be fully sufficient to re-load the example from the HF dataset deterministically.

**Checksums file (`slices/checksums.json`) must contain:**
- `global_seed` (int)
- `max_seq_len` and `safety_margin`
- `model_ids` (list)
- Per-task checksum entries:
  - `n_selected`
  - `sha256_sorted_example_ids` (sha256 of `"\n".join(sorted(example_id_list))`)

**Why reviewer-proof:** this makes G15 (slice integrity) mechanical and prevents “dataset drift” confounds.

---

## 3) Prompting + scope extraction + integrity hashes

### 3.1 `ria/prompts/templates.py`
**Purpose:** Build Template-A and Template-B prompts and extract scope/scaffold.

**Must contain:**
- Template-A and Template-B strings exactly as in SSOT.
- `build_prompt(task_id, example, template_id)` returning:
  - `prompt_text` (full string)
  - `scope_text` (BoolQ: passage + newline + question; MCQ: question)
  - `scope_spans_in_prompt` (list of (start,end) char offsets; used for scaffold masking; see `docs/design/pseudocode.md` §3.3–3.5)
  - `options` (list like [" A"," B",...])
  - `gold_label`
- `extract_scaffold_bytes(prompt_text)` returning:
  - `options_block_bytes`: from line starting with "Options:" through line starting with "Answer:" (inclusive)
  - `answer_marker_bytes`: bytes of the "Answer:" line
  - `scaffold_bytes`: bytes of the **masked prompt** (scope spans replaced by `<<SCOPE>>`) used to compute `prompt_scaffold_sha256` (see `docs/design/pseudocode.md` §3.5)

**Hard invariants:**
- For fixed (task_id, template_id), `options_block_bytes` and `answer_marker_bytes` are byte-identical across variants.

### 3.2 `ria/integrity/hashes.py`
**Purpose:** Compute SHA256 hashes for scaffold integrity.

**Must contain:**
- Pure function to hash byte strings.
- Output fields required by schema:
  - `prompt_sha256`, `prompt_scaffold_sha256`, `options_block_sha256`, `answer_marker_sha256`.

---

## 4) Hard gates: semantics + no truncation

### 4.1 `ria/gating/semantics.py`
**Purpose:** Provide `semcanon` and semantics invariance checking.

**Must contain:**
- `semcanon(scope)` implementing exactly:
  - NFC
  - remove invisibles
  - normalize curly quotes to ASCII
  - normalize dashes to hyphen
  - normalize whitespace (NBSP/tab/newline/carriage) to spaces
  - collapse multi-spaces and strip
- `check_semantics_invariance(clean_scope, variant_scope) -> (ok, reason)`

**Edge cases:**
- If operator is skipped by safety gate, semantics check still runs on unchanged scope and passes.

### 4.2 `ria/gating/truncation.py`
**Purpose:** No-truncation policy and paired drop metadata.

**Must contain:**
- Defaults: `max_seq_len=1024`, `safety_margin=32`.
- `would_truncate(tokenizer, prompt_text, max_option_len_tokens)` returning:
  - `was_truncated` (bool)
  - `orig_prompt_len_tokens`
  - `kept_len_tokens` (allowed length)
  - `trunc_suffix_sha256` (hash of dropped suffix token ids; empty if not truncated)

**Hard rule:**
- Main runs must never truncate; if any variant would truncate during slice selection, drop the whole example.

---

## 5) Operators + canonicalization

### 5.1 `ria/ops/registry.py`
- Must define `CORE_OPS = ["O1",..."O6"]` (normative order).
- Must define operator families mapping (quotes/dashes/whitespace_inject/wrap).

### 5.2 `ria/ops/operators.py`
**Purpose:** Apply operators to scope text (and only scope text).

**Must contain:**
- Entry: `apply_operator(operator_name, scope_text, example_key, placement_seed_offset=0)`.
- Safety gates:
  - Quotes ops skip if code/JSON/HTML-like patterns detected.
  - Hyphen op avoids numeric-minus contexts.
- Deterministic placement for O4/O5 using `GLOBAL_SEED`, `example_id`, `operator_name`, and `placement_seed_offset`.
- Event logging:
  - `operator_applied`, `event_count`, `event_positions` (internal), and `event_hist_20`.

### 5.3 `ria/ops/canonicalize.py`
**Purpose:** Implement canon_min and canon_full on scope text.

**Must contain:**
- `canon_min(scope)` and `canon_full(scope)` exactly per SSOT.
- Idempotence requirement: canon(canon(x)) == canon(x).

---

## 6) Scoring + option token metadata + TD

### 6.1 `ria/integrity/option_tokens.py`
**Purpose:** Persist per-model tokenization of option continuations.

**Must contain:**
- Create `outputs/metadata/<model>/option_tokens.json` with:
  - token ids and lengths for " A".." D"
  - `option_token_len_equal` and `length_disparity`
- Deterministic and stable across reruns.

### 6.2 `ria/scoring/logprob.py`
**Purpose:** Deterministic option scoring.

**Must contain:**
- If all option token lengths are 1: single next-token logprob.
- Else: teacher-forced mean logprob per option token sequence.
- Tie-break: if top1-top2 < 1e-6, choose lexicographically smallest label.
- Return: option scores, pred label, margin, top1_score, top2_score.

### 6.3 `ria/metrics/td.py`
**Purpose:** Tokenization Divergence on scope-only tokens.

**Must contain:**
- `TD_LCS_scope` in [0,1]
- `TD_Edit_scope` in [0,1]

---

## 7) Runners + logging

### 7.1 `scripts/run_main.py`
**Purpose:** Execute main sweep for one model.

**Must contain (CLI flags or config):**
- model id, tasks list, template_id, operators list, canon policy, output path.
- Emits JSONL rows that validate against `schemas/log_schema.json`.
- Uses slices from `slices/*.json`.

### 7.2 `ria/logging/writer.py`
**Purpose:** Central JSONL writer enforcing schema keys.

**Must contain:**
- One function to assemble a row from inputs and assert required keys are present.
- Optional “strict mode”: validate against schema on write.

---

## 8) Aggregation + bootstrap + plan enforcement

### 8.1 `ria/analysis/aggregate.py`
- Must build `outputs/tables/per_example.parquet` (or equivalent) and `outputs/tables/main_results.csv`.
- Must include columns needed by all figures (see `docs/design/figures.md`).

### 8.2 `ria/analysis/bootstrap.py`
- Must implement bootstrap CIs:
  - B=2000, stratified by gold label within task.
- Must emit CI columns for primary metrics.

### 8.3 `ria/analysis/plan_enforce.py`
- Must reject “primary outputs” that use items not in `plans/analysis_plan.yaml`.

---

## 9) Ablations + gates runner

### 9.1 `scripts/run_ablations.py`
- Must implement required ablations C/F/G and write JSONL outputs under `outputs/runs/ablations/`.

### 9.2 `ria/analysis/gates_runner.py` and `scripts/make_gates.py`
- Must implement gates G1–G15 and write `outputs/gates/report.md`.

---

## 10) Figures
- Figure scripts must follow `docs/design/figures.md` exactly.
- `scripts/make_figures.py` must render figs into `figures/` with stable names.

---

## 11) Tests (mechanical)
- Tests must exist for: prompt hash invariants, operator semantics + event hist, option token metadata + scoring determinism, TD range, schema validation, plan enforcement, gate runner.

---

## 12) Required log keys (summary)
All keys in `schemas/log_schema.json` are required. The most common failure points to guard:
- truncation fields (`was_truncated`, lengths, suffix hash)
- semantics hashes + violation fields
- scaffold hashes
- `event_hist_20` length exactly 20

