"""Main RIA sweep runner: emit schema-valid JSONL rows for one model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable

from ria.analysis.plan_enforce import PlanEnforcementError
from ria.data.loaders import NormalizedExample, load_task_candidates, load_tasks_config
from ria.gating.semantics import assert_or_report_semantic_invariance
from ria.gating.truncation import would_truncate
from ria.integrity.hashes import GLOBAL_SEED, compute_prompt_hashes
from ria.integrity.option_tokens import (
    OPTION_LABELS,
    build_and_write_option_token_metadata,
)
from ria.logging.writer import JsonlLogWriter
from ria.metrics.td import compute_td_metrics
from ria.ops.canonicalize import canon_full, canon_min
from ria.ops.operators import apply_operator
from ria.ops.registry import CORE_OPS
from ria.prompts.templates import build_prompt, build_prompt_from_scope
from ria.scoring.logprob import score_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, help="Model identifier.")
    parser.add_argument("--config", default="configs/tasks.yaml", help="Path to tasks YAML.")
    parser.add_argument(
        "--output-path",
        default=None,
        help="Path to output JSONL. Default: outputs/runs/<model_id>/main.jsonl",
    )
    parser.add_argument(
        "--tasks",
        default="boolq,arc_challenge,mmlu_subset",
        help="Comma-separated task IDs.",
    )
    parser.add_argument(
        "--operators",
        default="CLEAN,O1,O2,O3,O4,O5,O6",
        help="Comma-separated operators. Include CLEAN for baseline.",
    )
    parser.add_argument(
        "--canon-policies",
        default="none,full",
        help="Comma-separated canon policies from {none,min,full}.",
    )
    parser.add_argument(
        "--template-id",
        choices=["A", "B"],
        default="A",
        help="Prompt template ID.",
    )
    parser.add_argument(
        "--placement-seed-offset",
        type=int,
        default=0,
        help="Placement seed offset for O4/O5 robustness.",
    )
    parser.add_argument(
        "--max-examples-per-task",
        type=int,
        default=None,
        help="Optional cap per task (useful for tiny/sanity runs).",
    )
    parser.add_argument(
        "--backend",
        choices=["hf", "dummy"],
        default="hf",
        help="Model backend. Use `dummy` for offline/sanity runs.",
    )
    parser.add_argument(
        "--data-mode",
        choices=["dataset", "synthetic"],
        default="dataset",
        help="Use HF datasets + slices or built-in synthetic examples.",
    )
    parser.add_argument(
        "--schema-path",
        default="schemas/log_schema.json",
        help="JSON schema path for strict validation.",
    )
    parser.add_argument(
        "--strict-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Validate each row against schema while writing.",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run ID.")
    parser.add_argument(
        "--quantization",
        default="4bit-nf4",
        help="Quantization label for metadata/logging only.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional HF cache dir (e.g., E:/Model).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume from existing output JSONL by skipping already-written cells.",
    )
    parser.add_argument(
        "--progress-path",
        default=None,
        help="Optional checkpoint/progress JSON path. Default: <output>.progress.json",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Write progress checkpoint every N newly written rows.",
    )
    return parser.parse_args()


def run_sweep(
    *,
    model_id: str,
    config_path: str | Path,
    output_path: str | Path | None,
    task_ids: list[str],
    operators: list[str],
    canon_policies: list[str],
    template_id: str,
    placement_seed_offset: int,
    max_examples_per_task: int | None,
    backend: str,
    data_mode: str,
    schema_path: str | Path,
    strict_schema: bool,
    run_id: str | None,
    quantization: str,
    cache_dir: str | Path | None,
    resume: bool = False,
    progress_path: str | Path | None = None,
    checkpoint_every: int = 50,
) -> tuple[Path, int]:
    """Run the configured sweep and return (output_path, n_rows)."""
    _validate_lists(operators=operators, canon_policies=canon_policies)

    output = Path(output_path) if output_path else Path("outputs/runs") / model_id / "main.jsonl"
    cfg = load_tasks_config(config_path)
    trunc_cfg: dict[str, Any] = dict(cfg.get("truncation", {}))
    max_seq_len = int(trunc_cfg.get("max_seq_len", 1024))
    safety_margin = int(trunc_cfg.get("safety_margin", 32))

    runtime = _load_runtime(
        model_id=model_id,
        backend=backend,
        quantization=quantization,
        cache_dir=cache_dir,
    )
    tokenizer = runtime["tokenizer"]
    model = runtime["model"]
    model_revision = runtime["model_revision"]
    quantization_value = runtime["quantization"]

    option_metadata, _meta_path = build_and_write_option_token_metadata(
        model_id=model_id,
        tokenizer=tokenizer,
        output_root="outputs/metadata",
    )
    max_option_len = max(option_metadata.option_token_lens.values())

    task_examples, task_meta = _load_examples(
        config_path=config_path,
        task_ids=task_ids,
        data_mode=data_mode,
        max_examples_per_task=max_examples_per_task,
    )
    existing_keys: set[tuple[str, str, str, str, str, int]] = set()
    existing_rows = 0
    existing_run_id: str | None = None
    if resume and output.exists():
        existing_keys, existing_rows, existing_run_id = _load_existing_resume_keys(
            output=output,
            model_id=model_id,
        )
    run_identifier = run_id or existing_run_id or _default_run_id(model_id=model_id)
    run_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    git_commit = _detect_git_commit()
    progress = (
        Path(progress_path)
        if progress_path is not None
        else output.with_suffix(".progress.json")
    )
    expected_rows_total = sum(len(task_examples.get(task_id, [])) for task_id in task_ids) * len(
        operators
    ) * len(canon_policies)

    rows_written = 0
    rows_skipped = 0
    _write_progress_checkpoint(
        path=progress,
        payload={
            "status": "running",
            "model_id": model_id,
            "run_id": run_identifier,
            "output_path": str(output),
            "expected_rows_total": int(expected_rows_total),
            "rows_already_present": int(existing_rows),
            "rows_written_this_session": 0,
            "rows_skipped_resume": 0,
            "rows_total_now": int(existing_rows),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
                "+00:00", "Z"
            ),
        },
    )
    with JsonlLogWriter(
        output,
        schema_path=schema_path,
        strict=strict_schema,
        append=bool(resume and output.exists()),
        flush_each_write=True,
    ) as writer:
        for task_id in task_ids:
            examples = task_examples.get(task_id, [])
            if not examples:
                continue
            for example in examples:
                clean_bundle = build_prompt(task_id=task_id, example=asdict(example), template_id=template_id)
                clean_scope = clean_bundle.scope_text

                for operator_name in operators:
                    op_scope, op_fields = _apply_operator_or_clean(
                        task_id=task_id,
                        example_id=example.example_id,
                        operator_name=operator_name,
                        clean_scope=clean_scope,
                        placement_seed_offset=placement_seed_offset,
                    )
                    for canon_policy in canon_policies:
                        resume_key = _resume_row_key(
                            task_id=task_id,
                            example_id=example.example_id,
                            template_id=template_id,
                            operator_name=operator_name,
                            canon_policy=canon_policy,
                            placement_seed_offset=placement_seed_offset,
                        )
                        if resume and resume_key in existing_keys:
                            rows_skipped += 1
                            continue

                        final_scope = _apply_canon_policy(op_scope, canon_policy=canon_policy)
                        bundle = build_prompt_from_scope(
                            task_id=task_id,
                            example=asdict(example),
                            scope_text=final_scope,
                            template_id=template_id,
                        )
                        hashes = compute_prompt_hashes(
                            prompt_text=bundle.prompt_text,
                            scaffold_bytes=bundle.scaffold_bytes,
                            options_block_bytes=bundle.options_block_bytes,
                            answer_marker_bytes=bundle.answer_marker_bytes,
                        )
                        was_truncated, orig_len, kept_len, suffix_hash = would_truncate(
                            tokenizer=tokenizer,
                            full_prompt_text=bundle.prompt_text,
                            max_option_len_tokens_value=max_option_len,
                            max_seq_len=max_seq_len,
                            safety_margin=safety_margin,
                        )
                        semantics = assert_or_report_semantic_invariance(clean_scope, final_scope)
                        td = compute_td_metrics(clean_scope=clean_scope, variant_scope=final_scope, tokenizer=tokenizer)

                        labels = _labels_for_task(task_id)
                        token_ids_for_task = {
                            label: option_metadata.option_token_ids[label] for label in labels
                        }
                        score = score_options(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_text=bundle.prompt_text,
                            option_token_ids=token_ids_for_task,
                            labels=labels,
                        )
                        row = {
                            "run_id": run_identifier,
                            "git_commit": git_commit,
                            "timestamp_utc": run_timestamp,
                            "model_id": model_id,
                            "model_revision": model_revision,
                            "quantization": quantization_value,
                            "task_id": task_id,
                            "dataset": task_meta[task_id]["dataset"],
                            "split": task_meta[task_id]["split"],
                            "subject": example.subject,
                            "example_id": example.example_id,
                            "template_id": template_id,
                            "operator_name": operator_name,
                            "operator_params": _operator_params(operator_name),
                            "placement_seed_offset": int(placement_seed_offset),
                            "canon_policy": canon_policy,
                            "prompt_sha256": hashes["prompt_sha256"],
                            "prompt_scaffold_sha256": hashes["prompt_scaffold_sha256"],
                            "options_block_sha256": hashes["options_block_sha256"],
                            "answer_marker_sha256": hashes["answer_marker_sha256"],
                            "max_seq_len": max_seq_len,
                            "safety_margin": safety_margin,
                            "max_option_len_tokens": int(max_option_len),
                            "orig_prompt_len_tokens": int(orig_len),
                            "kept_len_tokens": int(kept_len),
                            "was_truncated": bool(was_truncated),
                            "trunc_suffix_sha256": str(suffix_hash),
                            "scope_clean_semcanon_sha256": semantics["scope_clean_semcanon_sha256"],
                            "scope_variant_semcanon_sha256": semantics["scope_variant_semcanon_sha256"],
                            "semantics_violation": bool(semantics["semantics_violation"]),
                            "violation_reason": semantics["violation_reason"],
                            "option_token_lens": _option_lens_for_task(
                                option_metadata.option_token_lens, labels
                            ),
                            "option_token_len_equal": _option_len_equal(
                                option_metadata.option_token_lens, labels
                            ),
                            "length_disparity": _option_len_disparity(
                                option_metadata.option_token_lens, labels
                            ),
                            "operator_applied": bool(op_fields["operator_applied"]),
                            "event_count": int(op_fields["event_count"]),
                            "event_hist_20": [int(v) for v in op_fields["event_hist_20"]],
                            "event_positions_sample": [
                                int(v) for v in op_fields["event_positions_sample"]
                            ],
                            "options": list(bundle.options),
                            "option_token_ids": [
                                [int(v) for v in token_ids_for_task[label]] for label in labels
                            ],
                            "option_scores": [float(v) for v in score.option_scores],
                            "pred_label": score.pred_label,
                            "gold_label": example.gold_label,
                            "correct": score.pred_label == example.gold_label,
                            "margin": float(score.margin),
                            "top1_score": float(score.top1_score),
                            "top2_score": float(score.top2_score),
                            "td_lcs_scope": float(td["td_lcs_scope"]),
                            "td_edit_scope": float(td["td_edit_scope"]),
                            "char_edit_rate_scope": float(td["char_edit_rate_scope"]),
                        }
                        writer.write(row)
                        rows_written += 1
                        existing_keys.add(resume_key)
                        if checkpoint_every > 0 and (rows_written % checkpoint_every == 0):
                            _write_progress_checkpoint(
                                path=progress,
                                payload={
                                    "status": "running",
                                    "model_id": model_id,
                                    "run_id": run_identifier,
                                    "output_path": str(output),
                                    "expected_rows_total": int(expected_rows_total),
                                    "rows_already_present": int(existing_rows),
                                    "rows_written_this_session": int(rows_written),
                                    "rows_skipped_resume": int(rows_skipped),
                                    "rows_total_now": int(existing_rows + rows_written),
                                    "updated_at_utc": datetime.now(timezone.utc)
                                    .isoformat(timespec="seconds")
                                    .replace("+00:00", "Z"),
                                },
                            )
    _write_progress_checkpoint(
        path=progress,
        payload={
            "status": "completed",
            "model_id": model_id,
            "run_id": run_identifier,
            "output_path": str(output),
            "expected_rows_total": int(expected_rows_total),
            "rows_already_present": int(existing_rows),
            "rows_written_this_session": int(rows_written),
            "rows_skipped_resume": int(rows_skipped),
            "rows_total_now": int(existing_rows + rows_written),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
                "+00:00", "Z"
            ),
        },
    )
    return output, rows_written


def main() -> None:
    args = parse_args()
    task_ids = _csv_list(args.tasks)
    operators = _csv_list(args.operators)
    canon_policies = _csv_list(args.canon_policies)

    output, n_rows = run_sweep(
        model_id=args.model_id,
        config_path=args.config,
        output_path=args.output_path,
        task_ids=task_ids,
        operators=operators,
        canon_policies=canon_policies,
        template_id=args.template_id,
        placement_seed_offset=args.placement_seed_offset,
        max_examples_per_task=args.max_examples_per_task,
        backend=args.backend,
        data_mode=args.data_mode,
        schema_path=args.schema_path,
        strict_schema=bool(args.strict_schema),
        run_id=args.run_id,
        quantization=args.quantization,
        cache_dir=args.cache_dir,
        resume=bool(args.resume),
        progress_path=args.progress_path,
        checkpoint_every=int(args.checkpoint_every),
    )
    print(f"[run_main] wrote {n_rows} rows to {output}")


def _resume_row_key(
    *,
    task_id: str,
    example_id: str,
    template_id: str,
    operator_name: str,
    canon_policy: str,
    placement_seed_offset: int,
) -> tuple[str, str, str, str, str, int]:
    return (
        str(task_id),
        str(example_id),
        str(template_id),
        str(operator_name),
        str(canon_policy),
        int(placement_seed_offset),
    )


def _load_existing_resume_keys(
    *,
    output: Path,
    model_id: str,
) -> tuple[set[tuple[str, str, str, str, str, int]], int, str | None]:
    keys: set[tuple[str, str, str, str, str, int]] = set()
    rows = 0
    first_run_id: str | None = None

    lines = output.read_text(encoding="utf-8").splitlines()
    for idx, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            if idx == len(lines):
                # Ignore a possibly truncated trailing line after hard interruption.
                break
            raise ValueError(f"Malformed JSON in existing output {output}:{idx}: {exc}") from exc

        row_model = str(row.get("model_id", ""))
        if row_model and row_model != model_id:
            raise ValueError(
                f"Refusing to resume from {output}: row model_id={row_model} != requested {model_id}"
            )
        if first_run_id is None:
            run_id_value = row.get("run_id")
            if run_id_value is not None:
                first_run_id = str(run_id_value)

        key = _resume_row_key(
            task_id=str(row.get("task_id", "")),
            example_id=str(row.get("example_id", "")),
            template_id=str(row.get("template_id", "")),
            operator_name=str(row.get("operator_name", "")),
            canon_policy=str(row.get("canon_policy", "")),
            placement_seed_offset=int(row.get("placement_seed_offset", 0)),
        )
        keys.add(key)
        rows += 1
    return keys, rows, first_run_id


def _write_progress_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_runtime(
    model_id: str,
    backend: str,
    quantization: str,
    cache_dir: str | Path | None,
) -> dict[str, Any]:
    if backend == "dummy":
        return {
            "tokenizer": DummyTokenizer(),
            "model": DummyCausalModel(),
            "model_revision": "dummy-revision",
            "quantization": "none",
        }

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dependency/runtime setup issue
        raise RuntimeError("transformers package is required for backend=hf") from exc

    hf_token = os.getenv("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        token=hf_token,
        cache_dir=str(cache_dir) if cache_dir else None,
    )

    model = _load_hf_model(
        model_id=model_id,
        token=hf_token,
        quantization=quantization,
        cache_dir=cache_dir,
    )
    model_revision = str(getattr(getattr(model, "config", None), "_commit_hash", "")) or "unknown"
    return {
        "tokenizer": tokenizer,
        "model": model,
        "model_revision": model_revision,
        "quantization": quantization,
    }


def _load_hf_model(
    model_id: str,
    token: str | None,
    quantization: str,
    cache_dir: str | Path | None,
) -> Any:
    from transformers import AutoModelForCausalLM

    quant = quantization.strip().lower()
    if quant == "4bit-nf4":
        try:  # pragma: no cover - hardware dependent
            import torch
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                quantization_config=bnb,
                device_map="auto",
                cache_dir=str(cache_dir) if cache_dir else None,
            )
            model.eval()
            return model
        except Exception as exc:  # pragma: no cover - hardware dependent
            raise RuntimeError(
                "Failed to load 4-bit model. Try --quantization none or check CUDA/bitsandbytes setup."
            ) from exc

    try:  # pragma: no cover - hardware dependent
        import torch

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=token,
            cache_dir=str(cache_dir) if cache_dir else None,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=token,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    model.eval()
    return model


def _load_examples(
    *,
    config_path: str | Path,
    task_ids: list[str],
    data_mode: str,
    max_examples_per_task: int | None,
) -> tuple[dict[str, list[NormalizedExample]], dict[str, dict[str, str]]]:
    if data_mode == "synthetic":
        examples = {
            task_id: _synthetic_examples(task_id)[: max_examples_per_task or 10]
            for task_id in task_ids
        }
        meta = {
            task_id: {"dataset": f"synthetic/{task_id}", "split": "synthetic"} for task_id in task_ids
        }
        return examples, meta

    cfg = load_tasks_config(config_path)
    global_seed = int(cfg.get("global_seed", GLOBAL_SEED))
    task_cfgs: dict[str, Any] = dict(cfg["tasks"])
    slices_dir = Path("slices")

    out_examples: dict[str, list[NormalizedExample]] = {}
    out_meta: dict[str, dict[str, str]] = {}
    for task_id in task_ids:
        if task_id not in task_cfgs:
            raise PlanEnforcementError(f"Task '{task_id}' not found in config")
        task_cfg = task_cfgs[task_id]
        candidates, _drops = load_task_candidates(task_id, task_cfg, global_seed=global_seed)
        selected_rows = json.loads((slices_dir / f"{task_id}.json").read_text(encoding="utf-8"))
        selected_ids = [str(row["example_id"]) for row in selected_rows]
        if max_examples_per_task is not None:
            selected_ids = selected_ids[: max_examples_per_task]

        candidate_by_id = {example.example_id: example for example in candidates}
        selected_examples: list[NormalizedExample] = []
        for example_id in selected_ids:
            example = candidate_by_id.get(example_id)
            if example is None:
                raise ValueError(f"Slice example_id not found in loaded candidates: {example_id}")
            selected_examples.append(example)

        out_examples[task_id] = selected_examples
        out_meta[task_id] = {
            "dataset": str(task_cfg["dataset"]),
            "split": str(task_cfg["split"]),
        }
    return out_examples, out_meta


def _apply_operator_or_clean(
    *,
    task_id: str,
    example_id: str,
    operator_name: str,
    clean_scope: str,
    placement_seed_offset: int,
) -> tuple[str, dict[str, Any]]:
    if operator_name == "CLEAN":
        return clean_scope, {
            "operator_applied": False,
            "event_count": 0,
            "event_hist_20": [0] * 20,
            "event_positions_sample": [],
        }
    result = apply_operator(
        operator_name=operator_name,
        scope_text=clean_scope,
        example_key={"task_id": task_id, "example_id": example_id},
        placement_seed_offset=placement_seed_offset,
    )
    return result.scope_text, {
        "operator_applied": result.operator_applied,
        "event_count": result.event_count,
        "event_hist_20": result.event_hist_20,
        "event_positions_sample": result.event_positions_sample,
    }


def _apply_canon_policy(scope_text: str, canon_policy: str) -> str:
    if canon_policy == "none":
        return scope_text
    if canon_policy == "min":
        return canon_min(scope_text)
    if canon_policy == "full":
        return canon_full(scope_text)
    raise ValueError(f"Unsupported canon policy: {canon_policy}")


def _labels_for_task(task_id: str) -> list[str]:
    if task_id == "boolq":
        return ["A", "B"]
    return ["A", "B", "C", "D"]


def _option_lens_for_task(
    all_lens: dict[str, int],
    labels: Iterable[str],
) -> dict[str, int | None]:
    label_set = set(labels)
    return {
        "A": int(all_lens["A"]),
        "B": int(all_lens["B"]),
        "C": int(all_lens["C"]) if "C" in label_set else None,
        "D": int(all_lens["D"]) if "D" in label_set else None,
    }


def _option_len_equal(all_lens: dict[str, int], labels: Iterable[str]) -> bool:
    used = [int(all_lens[label]) for label in labels]
    return max(used) == min(used)


def _option_len_disparity(all_lens: dict[str, int], labels: Iterable[str]) -> int:
    used = [int(all_lens[label]) for label in labels]
    return max(used) - min(used)


def _operator_params(operator_name: str) -> dict[str, Any]:
    if operator_name == "O4":
        return {"p": 0.30, "replacement": "NBSP"}
    if operator_name == "O5":
        return {"p": 0.10, "replacement": "TAB"}
    if operator_name == "O6":
        return {"wrap_col": 80}
    return {}


def _csv_list(raw: str) -> list[str]:
    items = [part.strip() for part in raw.split(",")]
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _validate_lists(*, operators: list[str], canon_policies: list[str]) -> None:
    valid_ops = {"CLEAN", *CORE_OPS}
    for op in operators:
        if op not in valid_ops:
            raise ValueError(f"Unsupported operator '{op}'. Valid operators: {sorted(valid_ops)}")

    valid_policies = {"none", "min", "full"}
    for policy in canon_policies:
        if policy not in valid_policies:
            raise ValueError(
                f"Unsupported canon policy '{policy}'. Valid policies: {sorted(valid_policies)}"
            )


def _default_run_id(model_id: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_part = model_id.replace("/", "__")
    return f"{ts}_{model_part}"


def _detect_git_commit() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if len(output) >= 7:
            return output
    except Exception:
        pass
    return "nogit000"


def _synthetic_examples(task_id: str) -> list[NormalizedExample]:
    if task_id == "boolq":
        return [
            NormalizedExample(
                task_id="boolq",
                dataset_index=0,
                example_id="boolq:synthetic:0",
                passage="Rain forms when moist air cools and condenses into droplets.",
                question="Does rain require condensation?",
                choices=None,
                gold_label="A",
                subject=None,
            ),
            NormalizedExample(
                task_id="boolq",
                dataset_index=1,
                example_id="boolq:synthetic:1",
                passage="The moon does not produce its own visible light.",
                question="Does the moon emit visible light by itself?",
                choices=None,
                gold_label="B",
                subject=None,
            ),
        ]
    if task_id == "arc_challenge":
        return [
            NormalizedExample(
                task_id="arc_challenge",
                dataset_index=0,
                example_id="arc_challenge:synthetic:0",
                passage=None,
                question="Which state of matter has a definite volume but no fixed shape?",
                choices=["solid", "liquid", "gas", "plasma"],
                gold_label="B",
                subject=None,
            ),
            NormalizedExample(
                task_id="arc_challenge",
                dataset_index=1,
                example_id="arc_challenge:synthetic:1",
                passage=None,
                question="What process moves water from plant roots to leaves?",
                choices=["evaporation", "condensation", "transpiration", "photosynthesis"],
                gold_label="C",
                subject=None,
            ),
        ]
    if task_id == "mmlu_subset":
        return [
            NormalizedExample(
                task_id="mmlu_subset",
                dataset_index=0,
                example_id="mmlu_subset:formal_logic:synthetic:0",
                passage=None,
                question="If P implies Q and P is true, what follows?",
                choices=["Q is true", "Q is false", "P is false", "No conclusion"],
                gold_label="A",
                subject="formal_logic",
            ),
            NormalizedExample(
                task_id="mmlu_subset",
                dataset_index=1,
                example_id="mmlu_subset:formal_logic:synthetic:1",
                passage=None,
                question="A valid argument guarantees what property?",
                choices=["True premises and true conclusion", "Truth preservation", "Circular reasoning", "Empirical support"],
                gold_label="B",
                subject="formal_logic",
            ),
        ]
    raise ValueError(f"Unsupported task_id for synthetic mode: {task_id}")


class DummyTokenizer:
    """Deterministic tokenizer for synthetic/offline runs."""

    _option_map = {
        " A": [1],
        " B": [2],
        " C": [3],
        " D": [4],
    }

    def __call__(
        self,
        text: str,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_token_type_ids: bool,
    ) -> dict[str, list[int]]:
        if text in self._option_map:
            ids = list(self._option_map[text])
        else:
            ids = [((ord(ch) * 31 + i) % 127) + 5 for i, ch in enumerate(text)]
        if add_special_tokens:
            ids = [101] + ids + [102]
        return {"input_ids": ids}


class DummyCausalModel:
    """Deterministic causal-lm stand-in returning shaped logits."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size

    def __call__(self, input_ids) -> dict[str, list[list[list[float]]]]:
        seq: list[int]
        if isinstance(input_ids, dict):
            candidate = input_ids.get("input_ids", [])
            if isinstance(candidate, list) and candidate and isinstance(candidate[0], list):
                seq = [int(v) for v in candidate[0]]
            else:
                seq = [int(v) for v in candidate]
        elif isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
            seq = [int(v) for v in input_ids[0]]
        else:
            seq = [int(v) for v in input_ids]

        logits: list[list[float]] = []
        for pos, token_id in enumerate(seq):
            base = (token_id + 17 * pos) % self.vocab_size
            row = [-abs(i - base) for i in range(self.vocab_size)]
            logits.append(row)
        return {"logits": [logits]}


if __name__ == "__main__":
    main()
