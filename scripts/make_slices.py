"""Build deterministic slices with semantics + no-truncation hard gates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ria.data.loaders import (
    NormalizedExample,
    deterministic_shuffle_indices,
    drop_to_row,
    load_task_candidates,
    load_tasks_config,
    to_slice_row,
)
from ria.gating.semantics import check_semantics_invariance
from ria.gating.truncation import (
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_SAFETY_MARGIN,
    max_option_len_tokens,
    would_truncate,
)
from ria.integrity.hashes import GLOBAL_SEED, seed_for_task, sha256_sorted_example_ids
from ria.ops.canonicalize import canon_full
from ria.ops.operators import apply_operator
from ria.ops.registry import CORE_OPS
from ria.prompts.templates import PromptBundle, build_prompt, build_prompt_from_scope

MODEL_A = "google/gemma-2-2b-it"
MODEL_B = "meta-llama/Meta-Llama-3-8B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tasks.yaml", help="Path to task configuration YAML.")
    parser.add_argument("--template-id", default="A", choices=["A"], help="Template to use for slicing.")
    parser.add_argument("--slices-dir", default="slices", help="Output directory for slice artifacts.")
    parser.add_argument("--drops-dir", default="outputs/drops", help="Output directory for drop logs.")
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Maximum sequence length for no-truncation gate.",
    )
    parser.add_argument(
        "--safety-margin",
        type=int,
        default=None,
        help="Safety margin tokens reserved for option continuations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_tasks_config(args.config)

    global_seed = int(cfg.get("global_seed", GLOBAL_SEED))
    model_ids = list(cfg.get("models", [MODEL_A, MODEL_B]))
    task_cfgs: dict[str, Any] = dict(cfg["tasks"])
    trunc_cfg: dict[str, Any] = dict(cfg.get("truncation", {}))

    max_seq_len = (
        int(args.max_seq_len)
        if args.max_seq_len is not None
        else int(trunc_cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    )
    safety_margin = (
        int(args.safety_margin)
        if args.safety_margin is not None
        else int(trunc_cfg.get("safety_margin", DEFAULT_SAFETY_MARGIN))
    )

    slices_dir = Path(args.slices_dir)
    drops_dir = Path(args.drops_dir)
    slices_dir.mkdir(parents=True, exist_ok=True)
    drops_dir.mkdir(parents=True, exist_ok=True)

    tokenizers = load_tokenizers(model_ids)
    max_option_lens = {
        model_id: max_option_len_tokens(tokenizer) for model_id, tokenizer in tokenizers.items()
    }

    all_preselect_drops: list[dict[str, Any]] = []
    semantics_drops: list[dict[str, Any]] = []
    truncation_drops: list[dict[str, Any]] = []
    checksum_tasks: dict[str, dict[str, Any]] = {}

    for task_id, task_cfg in task_cfgs.items():
        candidates, preselect_drops = load_task_candidates(task_id, task_cfg, global_seed=global_seed)
        all_preselect_drops.extend(drop_to_row(drop) for drop in preselect_drops)

        accepted = select_examples_for_task(
            task_id=task_id,
            candidates=candidates,
            target_n=int(task_cfg.get("target_n", 512)),
            template_id=args.template_id,
            model_ids=model_ids,
            tokenizers=tokenizers,
            max_option_lens=max_option_lens,
            max_seq_len=max_seq_len,
            safety_margin=safety_margin,
            global_seed=global_seed,
            semantics_drops=semantics_drops,
            truncation_drops=truncation_drops,
        )

        slice_rows = [to_slice_row(example) for example in accepted]
        write_json(slices_dir / f"{task_id}.json", slice_rows)

        example_ids = [example.example_id for example in accepted]
        checksum_tasks[task_id] = {
            "n_selected": len(example_ids),
            "sha256_sorted_example_ids": sha256_sorted_example_ids(example_ids),
        }

        print(
            f"[make_slices] task={task_id} accepted={len(accepted)} "
            f"candidates={len(candidates)} target={int(task_cfg.get('target_n', 512))}"
        )

    write_jsonl(drops_dir / "preselect.jsonl", all_preselect_drops)
    write_jsonl(drops_dir / "semantics.jsonl", semantics_drops)
    write_jsonl(drops_dir / "truncation.jsonl", truncation_drops)

    checksums = {
        "global_seed": global_seed,
        "max_seq_len": max_seq_len,
        "safety_margin": safety_margin,
        "model_ids": model_ids,
        "tasks": checksum_tasks,
    }
    write_json(slices_dir / "checksums.json", checksums)
    print(f"[make_slices] wrote checksums to {slices_dir / 'checksums.json'}")


def load_tokenizers(model_ids: list[str]) -> dict[str, Any]:
    """Load tokenizers for both models used by truncation gates."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dependency/runtime setup issue
        raise RuntimeError("transformers is required to load tokenizers") from exc

    tokenizers: dict[str, Any] = {}
    hf_token = os.getenv("HF_TOKEN")
    for model_id in model_ids:
        try:
            tokenizers[model_id] = AutoTokenizer.from_pretrained(
                model_id,
                use_fast=True,
                token=hf_token,
            )
        except Exception as exc:  # pragma: no cover - external auth/network state
            raise RuntimeError(
                "Failed to load tokenizer for model "
                f"'{model_id}'. If this is a gated Hugging Face repo, request access "
                "and authenticate via `huggingface-cli login` or `HF_TOKEN`."
            ) from exc
    return tokenizers


def select_examples_for_task(
    task_id: str,
    candidates: list[NormalizedExample],
    target_n: int,
    template_id: str,
    model_ids: list[str],
    tokenizers: dict[str, Any],
    max_option_lens: dict[str, int],
    max_seq_len: int,
    safety_margin: int,
    global_seed: int,
    semantics_drops: list[dict[str, Any]],
    truncation_drops: list[dict[str, Any]],
) -> list[NormalizedExample]:
    """Apply paired hard gates and return accepted examples."""
    accepted: list[NormalizedExample] = []
    traversal = deterministic_shuffle_indices(len(candidates), seed_for_task(task_id, global_seed))

    for candidate_idx in traversal:
        example = candidates[candidate_idx]
        variants = build_required_variants(task_id, example, template_id=template_id)

        clean_scope = variants["CLEAN"].scope_text
        semantics_ok = True
        for variant_name, bundle in variants.items():
            ok, reason = check_semantics_invariance(clean_scope, bundle.scope_text)
            if not ok:
                semantics_drops.append(
                    {
                        "task_id": task_id,
                        "example_id": example.example_id,
                        "dataset_index": example.dataset_index,
                        "variant_name": variant_name,
                        "reason": reason,
                    }
                )
                semantics_ok = False
                break

        if not semantics_ok:
            continue

        truncation_ok = True
        for model_id in model_ids:
            tokenizer = tokenizers[model_id]
            max_opt = max_option_lens[model_id]
            for variant_name, bundle in variants.items():
                truncated, orig_len, kept_len, suffix_hash = would_truncate(
                    tokenizer=tokenizer,
                    full_prompt_text=bundle.prompt_text,
                    max_option_len_tokens_value=max_opt,
                    max_seq_len=max_seq_len,
                    safety_margin=safety_margin,
                )
                if truncated:
                    truncation_drops.append(
                        {
                            "task_id": task_id,
                            "example_id": example.example_id,
                            "dataset_index": example.dataset_index,
                            "model_id": model_id,
                            "variant_name": variant_name,
                            "orig_prompt_len_tokens": orig_len,
                            "kept_len_tokens": kept_len,
                            "trunc_suffix_sha256": suffix_hash,
                            "reason": "would_truncate",
                        }
                    )
                    truncation_ok = False
                    break
            if not truncation_ok:
                break

        if not truncation_ok:
            continue

        accepted.append(example)
        if len(accepted) >= target_n:
            break

    return accepted


def build_required_variants(task_id: str, example: NormalizedExample, template_id: str) -> dict[str, PromptBundle]:
    """Build CLEAN, O1..O6, canon_full(CLEAN), canon_full(O1..O6) variants."""
    variants: dict[str, PromptBundle] = {}
    clean_bundle = build_prompt(task_id=task_id, example=example, template_id=template_id)
    clean_scope = clean_bundle.scope_text
    variants["CLEAN"] = clean_bundle
    variants["canon_full(CLEAN)"] = build_prompt_from_scope(
        task_id=task_id,
        example=example,
        scope_text=canon_full(clean_scope),
        template_id=template_id,
    )

    for operator_name in CORE_OPS:
        op_result = apply_operator(
            operator_name=operator_name,
            scope_text=clean_scope,
            example_key={"task_id": task_id, "example_id": example.example_id},
            placement_seed_offset=0,
        )
        variants[operator_name] = build_prompt_from_scope(
            task_id=task_id,
            example=example,
            scope_text=op_result.scope_text,
            template_id=template_id,
        )
        variants[f"canon_full({operator_name})"] = build_prompt_from_scope(
            task_id=task_id,
            example=example,
            scope_text=canon_full(op_result.scope_text),
            template_id=template_id,
        )

    return variants


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
