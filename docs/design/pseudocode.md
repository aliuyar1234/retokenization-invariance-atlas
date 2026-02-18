# RIA v1.1 — Implementation Pseudocode (No-code, normative clarifications)

This document is a **no-code** reference intended to eliminate “Codex guesswork” on
formulas and edge cases. It provides **pseudocode** only.

SSOT precedence:
1) `docs/design/spec_v1_1.md`
2) `docs/design/gates.md`
3) `docs/quality/TRACEABILITY.md`

---

## 1) Deterministic hashing and seeding

### 1.1 `stable_hash32(s)` (normative)
Use a **stable** hash (never Python’s built-in `hash()` because it is randomized per process).

Pseudocode:
```
FUNCTION stable_hash32(s: string) -> uint32:
  b = UTF8_ENCODE(s)
  d = SHA256(b)                 # 32-byte digest
  return UINT32_FROM_BYTES_BE(d[0:4])
```

### 1.2 Seed derivations (normative)
Constants:
- `GLOBAL_SEED = 20260217`

Pseudocode:
```
FUNCTION seed_for_task(task_id):
  return GLOBAL_SEED XOR stable_hash32("task|" + task_id)

FUNCTION seed_for_subject(subject):
  return GLOBAL_SEED XOR stable_hash32("subject|" + subject)

FUNCTION seed_for_operator(example_id, task_id, operator_name, placement_seed_offset):
  base = stable_hash32(
           "op|" + task_id + "|" + example_id + "|" + operator_name
         )
  return (GLOBAL_SEED XOR base XOR placement_seed_offset) mod 2^32
```

**Why this matters:** prevents Codex drift on seeds and guarantees rerun stability (G15).

---

## 2) Dataset normalization (loaders) — field mapping

### 2.1 Normalized example record (normative fields)
Every loader must return a normalized record:

```
record = {
  task_id: "boolq" | "arc_challenge" | "mmlu_subset",
  dataset_index: int,              # index within the HF split as loaded
  example_id: string,              # stable string (see below)
  passage: string | null,
  question: string,
  choices: [string,string,string,string] | null,
  gold_label: "A"|"B"|"C"|"D",
  subject: string | null
}
```

### 2.2 `example_id` (normative)

```
IF task_id in {"boolq","arc_challenge"}:
  example_id = task_id + ":" + STR(dataset_index)
IF task_id == "mmlu_subset":
  example_id = task_id + ":" + subject + ":" + STR(dataset_index)
```

**Why this matters:** stable IDs are required for deterministic seeds, slice checksums, and gate checks.

### 2.3 BoolQ mapping (`super_glue` / `boolq` / `validation`)
HF fields:
- `passage` (string)
- `question` (string)
- `label` (0/1)

Gold:
```
gold_label = "A" if label == 1 else "B"   # A=yes, B=no
```

### 2.4 ARC mapping (`ai2_arc` / `ARC-Challenge`)
HF typical structure:
- `question` is a dict with key `stem`
- `choices` is dict with keys `label` and `text`
- `answerKey` is one of A/B/C/D

Normalization pseudocode:
```
question = raw["question"]["stem"]
choices_raw = raw["choices"]

REQUIRE len(choices_raw["label"]) == 4 and len(choices_raw["text"]) == 4

Build a dict label->text, then order by ["A","B","C","D"]:
  choice_map = { label[i]: text[i] }
  choices = [choice_map["A"], choice_map["B"], choice_map["C"], choice_map["D"]]

gold_label = raw["answerKey"]
```

### 2.5 MMLU mapping (`cais/mmlu` / `test`)
HF typical fields:
- `subject` (string)
- `question` (string)
- `choices` (list of 4 strings)
- `answer` (int 0..3)

Gold:
```
gold_label = ["A","B","C","D"][answer]
```

---

## 3) Prompt building, scope extraction, and scaffold hashes

### 3.1 Newline policy (normative)
All prompts must use `\n` newlines only.

### 3.2 Prompt end marker (normative)
Prompt **must end** with the exact bytes of the final line:
- `"Answer:\n"`

### 3.3 Scope definition (normative)
```
IF task_id == "boolq":
  scope_parts = [PASSAGE, "\n", QUESTION]
  scope_text = CONCAT(scope_parts)
  scope_spans_in_prompt = [span_of(PASSAGE), span_of(QUESTION)]

IF task_id in {"arc_challenge","mmlu_subset"}:
  scope_text = QUESTION
  scope_spans_in_prompt = [span_of(QUESTION)]
```

**Note:** scope spans are character offsets into the full prompt string.

### 3.4 `options_block_bytes` and `answer_marker_bytes` extraction (normative)
Work line-based with line endings preserved.

Pseudocode:
```
FUNCTION split_lines_keepends(s):
  # returns list of lines, each ending with \n except maybe last (but ours must end with Answer:\n)

lines = split_lines_keepends(prompt_text)
idx_options = first i where lines[i] == "Options:\n"
idx_answer  = first i where lines[i] == "Answer:\n"

REQUIRE idx_options < idx_answer

options_block_bytes = BYTES(CONCAT(lines[idx_options : idx_answer+1]))
answer_marker_bytes = BYTES(lines[idx_answer])
```

### 3.5 `prompt_scaffold_sha256` (normative)
Compute scaffold hash by **masking scope spans** with a fixed placeholder.

Pseudocode:
```
PLACEHOLDER = "<<SCOPE>>"

FUNCTION mask_spans(text, spans_sorted):
  out = ""
  cursor = 0
  FOR (start,end) IN spans_sorted:
    out += text[cursor:start]
    out += PLACEHOLDER
    cursor = end
  out += text[cursor:]
  return out

masked = mask_spans(prompt_text, scope_spans_in_prompt_sorted)
prompt_scaffold_sha256 = SHA256_HEX(UTF8(masked))
prompt_sha256 = SHA256_HEX(UTF8(prompt_text))
options_block_sha256 = SHA256_HEX(options_block_bytes)
answer_marker_sha256 = SHA256_HEX(answer_marker_bytes)
```

**Why this matters:** prevents “operator touched scaffold” confounds and makes integrity checks mechanical (G4).

---

## 4) Semantics gate: `semcanon` (hard gate)

Pseudocode (exact step order):
```
FUNCTION semcanon(s):
  s = UNICODE_NORMALIZE_NFC(s)

  s = REMOVE_ALL_CHARS(s, [U+200B, U+200C, U+200D, U+FEFF])

  s = REPLACE(s, "’", "'")
  s = REPLACE(s, "“", "\"")
  s = REPLACE(s, "”", "\"")

  s = REPLACE(s, "–", "-")
  s = REPLACE(s, "—", "-")
  s = REPLACE(s, "−", "-")

  s = REPLACE(s, U+00A0, " ")        # NBSP
  s = REPLACE(s, "\t", " ")
  s = REPLACE(s, "\r", " ")
  s = REPLACE(s, "\n", " ")

  s = COLLAPSE_REGEX(s, " +", " ")
  s = STRIP(s)
  return s

FUNCTION semantics_ok(clean_scope, variant_scope):
  return semcanon(clean_scope) == semcanon(variant_scope)
```

---

## 5) No-truncation gate (hard gate)

Constants:
- `max_seq_len=1024`
- `safety_margin=32`

Pseudocode:
```
FUNCTION max_option_len_tokens(tokenizer, options=[" A"," B"," C"," D"]):
  lens = []
  FOR opt IN options:
    ids = TOKENIZE(tokenizer, opt, add_special_tokens=False)
    lens.append(LEN(ids))
  return MAX(lens)

FUNCTION would_truncate(tokenizer, prompt_text, max_option_len_tokens):
  ids = TOKENIZE(tokenizer, prompt_text, add_special_tokens=True)
  orig_len = LEN(ids)
  allowed_prompt_len = max_seq_len - safety_margin - max_option_len_tokens
  IF orig_len <= allowed_prompt_len:
    return (False, orig_len, orig_len, "")
  ELSE:
    dropped_suffix = ids[allowed_prompt_len:]
    suffix_hash = SHA256_HEX(BYTES_FROM_UINT32_LIST(dropped_suffix))
    return (True, orig_len, allowed_prompt_len, suffix_hash)
```

Paired design drop rule (normative):
```
IF any variant OR any model would_truncate == True:
  DROP the entire example from ALL variants and ALL models
```

---

## 6) Operators O1–O6 — exact safety gates and event logging

### 6.1 Event positions (normative)
- All `event_positions` are **character indices in the ORIGINAL pre-transform scope string**.
- `event_hist_20` is computed from these positions.

### 6.2 `event_hist_20` binning (normative)

Pseudocode:
```
FUNCTION pos_to_bin(pos, scope_len):
  IF scope_len <= 1:
    return 0
  p = pos / (scope_len - 1)          # normalized in [0,1]
  b = FLOOR(p * 20)
  IF b >= 20: b = 19
  IF b < 0: b = 0
  return b

FUNCTION make_event_hist_20(event_positions, scope_len):
  hist = [0,0,...] length 20
  FOR pos IN event_positions:
    hist[pos_to_bin(pos, scope_len)] += 1
  return hist
```

### 6.3 Quote operator safety gate (normative regex)
Skip O1 and O2 if scope matches any:
- triple backticks: ```
- HTML-like: `<[^>]+>`
- JSON-like start: `\{\s*"` or `:\s*"`
- code-like: `print\(` or `function\(`

Pseudocode:
```
FUNCTION quote_safety_skip(scope):
  return REGEX_MATCH(scope, "```|<[^>]+>|\\{\\s*\"|:\\s*\"|print\\(|function\\(")
```

### 6.4 O1 CurlyApostropheSwap
Pseudocode:
```
IF quote_safety_skip(scope):
  return (scope, operator_applied=False, event_positions=[])

Find matches of regex: (?<=[A-Za-z])'(?=[A-Za-z])
Replace each with ’ and record each match start index as an event position.
```

### 6.5 O2 CurlyDoubleQuoteSwap
Pseudocode:
```
IF quote_safety_skip(scope):
  return (scope, operator_applied=False, event_positions=[])

Find each occurrence of '"' (double quote)
Replace with ” and record index as event position.
```

### 6.6 O3 InWordHyphenToEndash (with numeric-minus exclusion)
Pseudocode:
```
Scan matches of regex: (?<=[A-Za-z])-(?=[A-Za-z])

But exclude any '-' that is a numeric minus:
  if REGEX_MATCH_AT(scope, position, "(^|\\s)-\\d") then skip

Replace remaining '-' with '–' and record positions.
```

### 6.7 O4/O5 whitespace injection placement (eligible spaces)
Eligibility (normative): a space at index i is eligible if:
- scope[i] == ' '
- i is not 0
- scope[i-1] != '\n'
- scope[i-1] != ' ' AND scope[i+1] != ' '  (avoid multi-space clusters)

Pseudocode:
```
FUNCTION eligible_space_indices(scope):
  idxs = []
  FOR i in [0..len(scope)-1]:
    IF scope[i] != ' ': CONTINUE
    IF i == 0: CONTINUE
    IF scope[i-1] == '\n': CONTINUE
    IF (i-1 >= 0 AND scope[i-1] == ' '): CONTINUE
    IF (i+1 < len(scope) AND scope[i+1] == ' '): CONTINUE
    idxs.append(i)
  return idxs

FUNCTION inject_whitespace(scope, p, replacement_char, seed):
  idxs = eligible_space_indices(scope)
  k = FLOOR(p * LEN(idxs))
  chosen = RNG(seed).CHOICE(idxs, size=k, replace=False)
  event_positions = SORT(chosen)

  # build output string while replacing chosen indices
  out = LIST_OF_CHARS(scope)
  FOR i IN chosen:
    out[i] = replacement_char
  return (JOIN(out), operator_applied=(k>0), event_positions)
```

O4 uses `replacement_char = NBSP` and p=0.30.
O5 uses `replacement_char = TAB` and p=0.10.

### 6.8 O6 SoftWrap80 (wrap points)
Pseudocode:
```
FUNCTION soft_wrap_80(scope):
  out = ""
  line_start = 0
  last_breakable_space = NONE
  event_positions = []

  FOR i in [0..len(scope)-1]:
    ch = scope[i]
    out += ch

    IF ch == ' ': last_breakable_space = i
    IF ch == '\n':
      line_start = i+1
      last_breakable_space = NONE
      CONTINUE

    IF (i - line_start) >= 80 AND last_breakable_space != NONE:
      # Replace the SPACE at last_breakable_space with NEWLINE in the output.
      # Record an event at that original position.
      event_positions.append(last_breakable_space)
      APPLY_REPLACEMENT_IN_OUT(at=last_breakable_space, from=' ', to='\n')
      line_start = last_breakable_space + 1
      last_breakable_space = NONE

  operator_applied = (LEN(event_positions) > 0)
  return (out, operator_applied, event_positions)
```

---

## 7) Canonicalization (mitigation)

### 7.1 `canon_min` (normative)
```
FUNCTION canon_min(scope):
  s = UNICODE_NORMALIZE_NFC(scope)
  s = REMOVE_ALL_CHARS(s, [U+200B, U+200C, U+200D, U+FEFF])
  s = REPLACE(s, NBSP, ' ')
  s = REPLACE(s, '\t', ' ')
  s = REPLACE(s, '\r', ' ')
  s = REPLACE(s, '\n', ' ')
  s = COLLAPSE_REGEX(s, ' +', ' ')
  s = STRIP(s)
  return s
```

### 7.2 `canon_full` (normative)
```
FUNCTION canon_full(scope):
  s = canon_min(scope)
  s = REPLACE(s, '’', "'")
  s = REPLACE(s, '“', '"')
  s = REPLACE(s, '”', '"')
  s = REPLACE(s, '–', '-')
  s = REPLACE(s, '—', '-')
  s = REPLACE(s, '−', '-')
  return s
```

Idempotence (must hold): `canon_p(canon_p(x)) == canon_p(x)`.

---

## 8) Option token metadata (per model)

Pseudocode:
```
FUNCTION build_option_tokens_json(model_id, tokenizer, task_type):
  IF task_type == "boolq":
    opts = [" A"," B"]
  ELSE:
    opts = [" A"," B"," C"," D"]

  token_ids = {label: TOKENIZE(tokenizer, opt, add_special_tokens=False) }
  lens = {label: LEN(token_ids[label]) }

  option_token_len_equal = (MAX(lens) == MIN(lens))
  length_disparity = MAX(lens) - MIN(lens)

  WRITE_JSON(outputs/metadata/<model>/option_tokens.json, {token_ids, lens, option_token_len_equal, length_disparity})
```

Note: even though BoolQ uses only A/B, we still compute max option len using A..D for truncation (conservative).

---

## 9) Deterministic scoring (logprob)

### 9.1 Single-step scoring (when each option is 1 token)
```
FUNCTION score_single_step(model, tokenizer, prompt_ids, option_token_ids):
  logits = FORWARD(model, prompt_ids).logits
  last_logits = logits[-1]               # next-token distribution
  logp = LOG_SOFTMAX(last_logits)
  scores = {}
  FOR label in option_token_ids:
    tid = option_token_ids[label][0]
    scores[label] = logp[tid]
  return scores
```

### 9.2 Teacher-forced mean logprob (general)
```
FUNCTION score_teacher_forced(model, tokenizer, prompt_ids, option_ids):
  # Build input = prompt + option_ids, then compute logprobs of option tokens.
  full_ids = CONCAT(prompt_ids, option_ids)
  logits = FORWARD(model, full_ids).logits

  # For each option token at position t, use logits at position (prompt_len + t - 1)
  sum_logp = 0
  FOR t in [0..len(option_ids)-1]:
    pos = (LEN(prompt_ids) + t - 1)
    logp = LOG_SOFTMAX(logits[pos])
    sum_logp += logp[ option_ids[t] ]

  return sum_logp / LEN(option_ids)
```

### 9.3 Prediction, margin, tie-break (normative)
```
top1_label, top1 = ARGMAX(scores)
top2 = SECOND_LARGEST(scores)
margin = top1 - top2

IF (top1 - top2) < 1e-6:
  pred_label = LEXICOGRAPHIC_MIN(argmax_tied_labels)
ELSE:
  pred_label = top1_label
```

---

## 10) Derived per-example metrics

Definitions:
```
flip = 1 if pred_label_variant != pred_label_clean else 0
abs_delta_margin = ABS(margin_variant - margin_clean)

char_edit_rate_scope = LEVENSHTEIN_DISTANCE(clean_scope, variant_scope) / MAX(LEN(clean_scope), LEN(variant_scope))
```

---

## 11) Tokenization divergence TD (scope-only)

Let `a = TOKENIZE(clean_scope, add_special_tokens=False)` and `b = TOKENIZE(variant_scope, add_special_tokens=False)`.

### 11.1 TD_LCS_scope (primary)
```
L = LCS_LENGTH(a, b)
td_lcs = 1 - L / MAX(LEN(a), LEN(b))
```

### 11.2 TD_Edit_scope (secondary)
```
E = EDIT_DISTANCE(a, b)
td_edit = E / MAX(LEN(a), LEN(b))
```

Note: Use a C-optimized library for LCS/edit if possible (e.g., RapidFuzz) to keep within 24h.

---

## 12) Aggregates: Acc, ΔAcc_pp, RIS, Flip-rate

Per cell `(model_id, task_id, operator_name, canon_policy, template_id)`:
```
Acc = MEAN(correct)
Flip_rate = MEAN(flip)
DeltaAcc_pp = 100 * (Acc_variant - Acc_clean)
RIS = Acc_variant / MAX(Acc_clean, 1e-6)
```

---

## 13) Bootstrap CIs (stratified by gold label)

Pseudocode:
```
FUNCTION stratified_bootstrap(rows, B, seed):
  # rows contain gold_label and the metric values.
  strata = GROUP_BY(rows, key=gold_label)

  rng = RNG(seed)
  boot_stats = []

  FOR b in [1..B]:
    sample = []
    FOR each label in strata:
      group = strata[label]
      sample += RESAMPLE_WITH_REPLACEMENT(group, size=LEN(group), rng=rng)
    boot_stats.append( COMPUTE_STAT(sample) )

  CI_low = PERCENTILE(boot_stats, 2.5)
  CI_high = PERCENTILE(boot_stats, 97.5)
  return (CI_low, CI_high)
```

---

## 14) Spearman correlations (TD vs flip / TD vs |Δmargin|)

Tie handling is normative:
- Convert values to ranks using **average ranks for ties**.

Pseudocode:
```
FUNCTION spearman_rho(x, y):
  rx = RANKDATA(x, method="average")
  ry = RANKDATA(y, method="average")
  return PEARSON_CORRELATION(rx, ry)
```

---

## 15) Template dependence ablation (G6)

For each `(model, task)`:
1) Compute operator metric per operator under Template A: `metric_A[op]`.
2) Compute operator metric per operator under Template B: `metric_B[op]`.
3) Convert to ranks (descending by performance drop magnitude, or define consistent ordering).

Normative ranking target:
- Rank operators by **ΔAcc_pp** (more negative = “worse”).
- If tie within `1e-9`, tie-break lexicographically by operator name.

Pseudocode:
```
ops = ["O1","O2","O3","O4","O5","O6"]

FUNCTION op_rank(metric_by_op):
  # Sort by metric ascending (more negative first)
  sorted_ops = SORT(ops, key=(metric_by_op[op], op))
  ranks = RANK_FROM_SORTED_LIST(sorted_ops)   # 1..6
  return ranks

rho = SPEARMAN(ranks_A, ranks_B)
```

Gate rule: median rho ≥ 0.75 and min rho ≥ 0.50 across the 6 `(model×task)` settings.

---

## 16) Placement robustness ablation (G7)

For each operator op in {O4,O5} and each `(model, task)`:

```
Compute Acc_clean once.
For seed_offset in {0,1,2,3}:
  compute Acc_pert(seed_offset)
  RIS_seed = Acc_pert / Acc_clean
  Flip_seed = mean(flip)

range_RIS = max(RIS_seed) - min(RIS_seed)
range_Flip = max(Flip_seed) - min(Flip_seed)
```

Gate rule: range_RIS ≤ 0.01 AND range_Flip ≤ 0.01 for ≥5/6 settings per operator.

---

## 17) Canonicalization policy selection (G8)

Compute `ΔAcc_clean_to_canon_full = Acc(canon_full(clean)) - Acc(clean)` and bootstrap CI.

Decision rule (normative):
```
IF for all (model,task): CI_low(ΔAcc_clean_to_canon_full) >= -0.3pp:
  main_policy = "full"
ELSE:
  main_policy = "min"
```

---

## 18) BH-FDR (exploratory only, optional)

If producing per-cell “flags”:
```
Given p-values p1..pm:
  sort by p ascending => p_(1)..p_(m)
  find k = max{i: p_(i) <= (i/m)*q}
  mark p_(1..k) as significant
```

P-values source (normative): `bootstrap_p_two_sided`:
```
p = 2 * min( fraction(boot_stat >= 0), fraction(boot_stat <= 0) )
```

---

## 19) Gate runner summary pseudocode

```
FUNCTION run_all_gates():
  load main JSONL rows (both models)
  load ablation tables

  G1: assert all was_truncated == False
  G2: assert paired coverage per (task,example,model,template)
  G3: assert all semantics_violation == False
  G4: assert scaffold hashes invariant within (task,template,model)
  G5: assert option token metadata exists + stable hash
  G6: assert template rho thresholds
  G7: assert placement ranges threshold logic (>=5/6)
  G8: assert selected canon policy meets no-harm bound
  G9: assert recoverability usefulness for >=2 families
  G10: assert TD->flip correlation thresholds
  G11: validate rows against json schema
  G12: determinism replay subset pass
  G13: analysis plan enforcement
  G14: figure regeneration check (files exist, stable names)
  G15: slices checksum stable

  write outputs/gates/report.md with per-gate: PASS/FAIL, summary stats, pointers
```

---

## 20) Fig 7 hotspot map computation (no extra inference)

Given per-row `event_hist_20` and `flip`:
```
For each family f, bin b:
  rows_fb = rows where operator_family==f AND event_hist_20[b] > 0
  flip_rate_given_event = MEAN(rows_fb.flip)

Optionally also compute event_presence_rate = MEAN( event_hist_20[b] > 0 )
```
