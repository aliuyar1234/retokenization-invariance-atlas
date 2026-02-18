"""Verify Phase 04 gates: option metadata, scoring determinism, TD scope-only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ria.data.loaders import load_tasks_config
from ria.integrity.hashes import compute_prompt_hashes
from ria.integrity.option_tokens import (
    build_and_write_option_token_metadata,
    metadata_file_sha256,
)
from ria.metrics.td import compute_td_metrics
from ria.prompts.templates import build_prompt
from ria.scoring.logprob import score_options
from scripts.make_slices import load_tokenizers


@dataclass(frozen=True)
class _DeterministicModel:
    vocab_size: int = 1024

    def __call__(self, input_ids):
        if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
            seq = input_ids[0]
        else:
            seq = input_ids
        logits = []
        for pos, token_id in enumerate(seq):
            base = (int(token_id) + pos) % self.vocab_size
            row = [-abs(i - base) for i in range(self.vocab_size)]
            logits.append(row)
        return {"logits": [logits]}


@dataclass(frozen=True)
class _MiniTokenizer:
    def __call__(
        self,
        text: str,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_token_type_ids: bool,
    ) -> dict[str, list[int]]:
        if text == " A":
            ids = [1]
        elif text == " B":
            ids = [2]
        elif text == " C":
            ids = [3, 30]
        elif text == " D":
            ids = [4]
        else:
            ids = [((ord(ch) % 17) + 5) for ch in text]
        if add_special_tokens:
            ids = [101] + ids + [102]
        return {"input_ids": ids}


def main() -> int:
    cfg = load_tasks_config("configs/tasks.yaml")
    model_ids = list(cfg["models"])
    tokenizers = load_tokenizers(model_ids)

    g1_fail = 0
    g2_fail = 0
    g3_fail = 0

    # P04-G1 metadata exists + stable across reruns.
    before_hashes: dict[str, str] = {}
    for model_id in model_ids:
        _meta, path = build_and_write_option_token_metadata(
            model_id=model_id,
            tokenizer=tokenizers[model_id],
            output_root="outputs/metadata",
        )
        before_hashes[model_id] = metadata_file_sha256(path)

    after_hashes: dict[str, str] = {}
    for model_id in model_ids:
        _meta, path = build_and_write_option_token_metadata(
            model_id=model_id,
            tokenizer=tokenizers[model_id],
            output_root="outputs/metadata",
        )
        after_hashes[model_id] = metadata_file_sha256(path)
        if before_hashes[model_id] != after_hashes[model_id]:
            g1_fail += 1
            print(f"[verify_phase04] G1 metadata hash drift model={model_id}")

    # P04-G2 scoring determinism on mini-set.
    model = _DeterministicModel(vocab_size=256)
    first_tokenizer = _MiniTokenizer()
    first_metadata, _ = build_and_write_option_token_metadata(
        model_id="mini-tokenizer",
        tokenizer=first_tokenizer,
        output_root="outputs/metadata",
    )
    option_ids = first_metadata.option_token_ids

    prompts = [f"Determinism prompt {i}" for i in range(10)]
    for prompt in prompts:
        first = score_options(
            model=model,
            tokenizer=first_tokenizer,
            prompt_text=prompt,
            option_token_ids=option_ids,
            labels=["A", "B", "C", "D"],
        )
        second = score_options(
            model=model,
            tokenizer=first_tokenizer,
            prompt_text=prompt,
            option_token_ids=option_ids,
            labels=["A", "B", "C", "D"],
        )
        if first.pred_label != second.pred_label:
            g2_fail += 1
            print(f"[verify_phase04] G2 pred drift prompt={prompt}")
        if first.option_scores != second.option_scores:
            g2_fail += 1
            print(f"[verify_phase04] G2 option score drift prompt={prompt}")
        first_rank = sorted(first.option_score_map.items(), key=lambda kv: kv[1], reverse=True)
        second_rank = sorted(second.option_score_map.items(), key=lambda kv: kv[1], reverse=True)
        if [x[0] for x in first_rank] != [x[0] for x in second_rank]:
            g2_fail += 1
            print(f"[verify_phase04] G2 ranking drift prompt={prompt}")

    # P04-G3 TD is scope-only (independent of scaffold changes).
    example = {
        "task_id": "arc_challenge",
        "dataset_index": 0,
        "example_id": "arc_challenge:0",
        "passage": None,
        "question": "Which object rolls farthest down the ramp?",
        "choices": ["Option A", "Option B", "Option C", "Option D"],
        "gold_label": "A",
        "subject": None,
    }
    prompt_a = build_prompt("arc_challenge", example, template_id="A")
    prompt_b = build_prompt("arc_challenge", example, template_id="B")

    hashes_a = compute_prompt_hashes(
        prompt_text=prompt_a.prompt_text,
        scaffold_bytes=prompt_a.scaffold_bytes,
        options_block_bytes=prompt_a.options_block_bytes,
        answer_marker_bytes=prompt_a.answer_marker_bytes,
    )
    hashes_b = compute_prompt_hashes(
        prompt_text=prompt_b.prompt_text,
        scaffold_bytes=prompt_b.scaffold_bytes,
        options_block_bytes=prompt_b.options_block_bytes,
        answer_marker_bytes=prompt_b.answer_marker_bytes,
    )
    if hashes_a["prompt_scaffold_sha256"] == hashes_b["prompt_scaffold_sha256"]:
        g3_fail += 1
        print("[verify_phase04] G3 expected different scaffold hashes for template A/B")

    metrics = compute_td_metrics(prompt_a.scope_text, prompt_b.scope_text, tokenizer=first_tokenizer)
    if metrics["td_lcs_scope"] != 0.0 or metrics["td_edit_scope"] != 0.0:
        g3_fail += 1
        print("[verify_phase04] G3 scope-only TD violated by scaffold differences")

    print(f"[verify_phase04] g1_failures={g1_fail}")
    print(f"[verify_phase04] g2_failures={g2_fail}")
    print(f"[verify_phase04] g3_failures={g3_fail}")
    if g1_fail or g2_fail or g3_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
