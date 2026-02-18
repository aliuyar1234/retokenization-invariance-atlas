"""Run required ablations (template dependence, placement robustness, canon compare)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable

from ria.ops.registry import CORE_OPS
from scripts.run_main import run_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation",
        choices=["template_dependence", "placement_robustness", "canon_compare", "all"],
        default="all",
        help="Which required ablation to run.",
    )
    parser.add_argument(
        "--models",
        default="google/gemma-2-2b-it,meta-llama/Meta-Llama-3-8B-Instruct",
        help="Comma-separated model IDs.",
    )
    parser.add_argument(
        "--tasks",
        default="boolq,arc_challenge,mmlu_subset",
        help="Comma-separated task IDs.",
    )
    parser.add_argument("--config", default="configs/tasks.yaml", help="Task config path.")
    parser.add_argument("--schema-path", default="schemas/log_schema.json", help="Log schema path.")
    parser.add_argument(
        "--output-root",
        default="outputs/runs/ablations",
        help="Ablation output root (final + parts).",
    )
    parser.add_argument(
        "--main-root",
        default="outputs/runs",
        help="Root where per-model main outputs live.",
    )
    parser.add_argument(
        "--template-subset-n",
        type=int,
        default=128,
        help="N per task for template dependence ablation.",
    )
    parser.add_argument(
        "--placement-subset-n",
        type=int,
        default=128,
        help="N per task for placement robustness ablation.",
    )
    parser.add_argument(
        "--canon-subset-n",
        type=int,
        default=256,
        help="N per task for canon_min vs canon_full ablation.",
    )
    parser.add_argument(
        "--reuse-main",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse rows from main runs where possible.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume model-part files when possible.",
    )
    parser.add_argument(
        "--strict-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Validate rows while writing fresh rows via run_sweep.",
    )
    parser.add_argument(
        "--backend",
        choices=["hf", "dummy"],
        default="hf",
        help="Inference backend for newly computed rows.",
    )
    parser.add_argument(
        "--quantization",
        default="none",
        help="Quantization label passed to run_sweep.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional HF cache directory.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Progress checkpoint frequency for run_sweep.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = _csv_list(args.models)
    task_ids = _csv_list(args.tasks)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    main_root = Path(args.main_root)

    ablations = (
        ["template_dependence", "placement_robustness", "canon_compare"]
        if args.ablation == "all"
        else [args.ablation]
    )

    for ablation in ablations:
        if ablation == "template_dependence":
            _run_template_dependence(
                models=models,
                task_ids=task_ids,
                config_path=args.config,
                schema_path=args.schema_path,
                subset_n=int(args.template_subset_n),
                main_root=main_root,
                output_root=output_root,
                reuse_main=bool(args.reuse_main),
                resume=bool(args.resume),
                strict_schema=bool(args.strict_schema),
                backend=args.backend,
                quantization=args.quantization,
                cache_dir=args.cache_dir,
                checkpoint_every=int(args.checkpoint_every),
            )
        elif ablation == "placement_robustness":
            _run_placement_robustness(
                models=models,
                task_ids=task_ids,
                config_path=args.config,
                schema_path=args.schema_path,
                subset_n=int(args.placement_subset_n),
                main_root=main_root,
                output_root=output_root,
                reuse_main=bool(args.reuse_main),
                resume=bool(args.resume),
                strict_schema=bool(args.strict_schema),
                backend=args.backend,
                quantization=args.quantization,
                cache_dir=args.cache_dir,
                checkpoint_every=int(args.checkpoint_every),
            )
        elif ablation == "canon_compare":
            _run_canon_compare(
                models=models,
                task_ids=task_ids,
                config_path=args.config,
                schema_path=args.schema_path,
                subset_n=int(args.canon_subset_n),
                main_root=main_root,
                output_root=output_root,
                reuse_main=bool(args.reuse_main),
                resume=bool(args.resume),
                strict_schema=bool(args.strict_schema),
                backend=args.backend,
                quantization=args.quantization,
                cache_dir=args.cache_dir,
                checkpoint_every=int(args.checkpoint_every),
            )
        else:
            raise ValueError(f"Unsupported ablation: {ablation}")


def _run_template_dependence(
    *,
    models: list[str],
    task_ids: list[str],
    config_path: str,
    schema_path: str,
    subset_n: int,
    main_root: Path,
    output_root: Path,
    reuse_main: bool,
    resume: bool,
    strict_schema: bool,
    backend: str,
    quantization: str,
    cache_dir: str | None,
    checkpoint_every: int,
) -> None:
    selected = _selected_example_ids(task_ids=task_ids, subset_n=subset_n)
    part_paths: list[Path] = []

    for model_id in models:
        main_path = main_root / model_id / "main.jsonl"
        part_path = output_root / "_parts" / "template_dependence" / f"{_model_slug(model_id)}.jsonl"
        _prepare_part_path(path=part_path, resume=resume)
        part_paths.append(part_path)

        if reuse_main:
            copied = _append_reuse_rows(
                main_path=main_path,
                part_path=part_path,
                predicate=lambda row: _row_in_selected_subset(
                    row=row,
                    selected_example_ids=selected,
                    task_ids=task_ids,
                )
                and str(row.get("template_id")) == "A"
                and str(row.get("canon_policy")) == "none"
                and int(row.get("placement_seed_offset", 0)) == 0
                and str(row.get("operator_name")) in {"CLEAN", *CORE_OPS},
            )
            print(
                f"[run_ablations][template_dependence] model={model_id} reused_templateA_rows={copied}"
            )

        # Compute Template-B rows (Template-A comes from main reuse).
        run_id = _ablation_run_id("template_dependence", model_id=model_id)
        _out, n_rows = run_sweep(
            model_id=model_id,
            config_path=config_path,
            output_path=part_path,
            task_ids=task_ids,
            operators=["CLEAN", *CORE_OPS],
            canon_policies=["none"],
            template_id="B",
            placement_seed_offset=0,
            max_examples_per_task=subset_n,
            backend=backend,
            data_mode="dataset",
            schema_path=schema_path,
            strict_schema=strict_schema,
            run_id=run_id,
            quantization=quantization,
            cache_dir=cache_dir,
            resume=True,
            progress_path=part_path.with_suffix(".progress.json"),
            checkpoint_every=checkpoint_every,
        )
        print(
            f"[run_ablations][template_dependence] model={model_id} wrote_templateB_rows={n_rows}"
        )

    final_path = output_root / "template_dependence.jsonl"
    written = _merge_parts(part_paths=part_paths, output_path=final_path)
    print(f"[run_ablations][template_dependence] merged_rows={written} -> {final_path}")


def _run_placement_robustness(
    *,
    models: list[str],
    task_ids: list[str],
    config_path: str,
    schema_path: str,
    subset_n: int,
    main_root: Path,
    output_root: Path,
    reuse_main: bool,
    resume: bool,
    strict_schema: bool,
    backend: str,
    quantization: str,
    cache_dir: str | None,
    checkpoint_every: int,
) -> None:
    selected = _selected_example_ids(task_ids=task_ids, subset_n=subset_n)
    part_paths: list[Path] = []

    for model_id in models:
        main_path = main_root / model_id / "main.jsonl"
        part_path = output_root / "_parts" / "placement_robustness" / f"{_model_slug(model_id)}.jsonl"
        _prepare_part_path(path=part_path, resume=resume)
        part_paths.append(part_path)

        if reuse_main:
            copied = _append_reuse_rows(
                main_path=main_path,
                part_path=part_path,
                predicate=lambda row: _row_in_selected_subset(
                    row=row,
                    selected_example_ids=selected,
                    task_ids=task_ids,
                )
                and str(row.get("template_id")) == "A"
                and str(row.get("canon_policy")) == "none"
                and int(row.get("placement_seed_offset", 0)) == 0
                and str(row.get("operator_name")) in {"O4", "O5"},
            )
            print(
                f"[run_ablations][placement_robustness] model={model_id} reused_seed0_rows={copied}"
            )

        seeds = [1, 2, 3] if reuse_main else [0, 1, 2, 3]
        for offset in seeds:
            run_id = _ablation_run_id("placement_robustness", model_id=model_id, seed_offset=offset)
            _out, n_rows = run_sweep(
                model_id=model_id,
                config_path=config_path,
                output_path=part_path,
                task_ids=task_ids,
                operators=["O4", "O5"],
                canon_policies=["none"],
                template_id="A",
                placement_seed_offset=int(offset),
                max_examples_per_task=subset_n,
                backend=backend,
                data_mode="dataset",
                schema_path=schema_path,
                strict_schema=strict_schema,
                run_id=run_id,
                quantization=quantization,
                cache_dir=cache_dir,
                resume=True,
                progress_path=part_path.with_suffix(".progress.json"),
                checkpoint_every=checkpoint_every,
            )
            print(
                f"[run_ablations][placement_robustness] model={model_id} seed={offset} wrote_rows={n_rows}"
            )

    final_path = output_root / "placement_robustness.jsonl"
    written = _merge_parts(part_paths=part_paths, output_path=final_path)
    print(f"[run_ablations][placement_robustness] merged_rows={written} -> {final_path}")


def _run_canon_compare(
    *,
    models: list[str],
    task_ids: list[str],
    config_path: str,
    schema_path: str,
    subset_n: int,
    main_root: Path,
    output_root: Path,
    reuse_main: bool,
    resume: bool,
    strict_schema: bool,
    backend: str,
    quantization: str,
    cache_dir: str | None,
    checkpoint_every: int,
) -> None:
    selected = _selected_example_ids(task_ids=task_ids, subset_n=subset_n)
    part_paths: list[Path] = []

    for model_id in models:
        main_path = main_root / model_id / "main.jsonl"
        part_path = output_root / "_parts" / "canon_compare" / f"{_model_slug(model_id)}.jsonl"
        _prepare_part_path(path=part_path, resume=resume)
        part_paths.append(part_path)

        if reuse_main:
            copied = _append_reuse_rows(
                main_path=main_path,
                part_path=part_path,
                predicate=lambda row: _row_in_selected_subset(
                    row=row,
                    selected_example_ids=selected,
                    task_ids=task_ids,
                )
                and str(row.get("template_id")) == "A"
                and int(row.get("placement_seed_offset", 0)) == 0
                and str(row.get("operator_name")) in {"CLEAN", *CORE_OPS}
                and str(row.get("canon_policy")) in {"none", "full"},
            )
            print(
                f"[run_ablations][canon_compare] model={model_id} reused_none_full_rows={copied}"
            )

        # Compute canon_min rows only (none/full are reused from main).
        run_id = _ablation_run_id("canon_compare", model_id=model_id)
        _out, n_rows = run_sweep(
            model_id=model_id,
            config_path=config_path,
            output_path=part_path,
            task_ids=task_ids,
            operators=["CLEAN", *CORE_OPS],
            canon_policies=["min"],
            template_id="A",
            placement_seed_offset=0,
            max_examples_per_task=subset_n,
            backend=backend,
            data_mode="dataset",
            schema_path=schema_path,
            strict_schema=strict_schema,
            run_id=run_id,
            quantization=quantization,
            cache_dir=cache_dir,
            resume=True,
            progress_path=part_path.with_suffix(".progress.json"),
            checkpoint_every=checkpoint_every,
        )
        print(f"[run_ablations][canon_compare] model={model_id} wrote_canon_min_rows={n_rows}")

    final_path = output_root / "canon_compare.jsonl"
    written = _merge_parts(part_paths=part_paths, output_path=final_path)
    print(f"[run_ablations][canon_compare] merged_rows={written} -> {final_path}")


def _selected_example_ids(*, task_ids: list[str], subset_n: int) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for task_id in task_ids:
        path = Path("slices") / f"{task_id}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        selected_rows = rows[: max(0, int(subset_n))]
        out[task_id] = {str(row["example_id"]) for row in selected_rows}
    return out


def _prepare_part_path(*, path: Path, resume: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        return
    if path.exists():
        path.unlink()


def _append_reuse_rows(
    *,
    main_path: Path,
    part_path: Path,
    predicate: Callable[[dict[str, Any]], bool],
) -> int:
    if not main_path.exists():
        raise FileNotFoundError(f"Main run not found for reuse: {main_path}")

    existing_keys = _load_row_keys(part_path)
    copied = 0
    with main_path.open("r", encoding="utf-8") as src, part_path.open("a", encoding="utf-8", newline="\n") as dst:
        for raw in src:
            text = raw.strip()
            if not text:
                continue
            row = json.loads(text)
            if not predicate(row):
                continue
            key = _row_key(row)
            if key in existing_keys:
                continue
            dst.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            existing_keys.add(key)
            copied += 1
    return copied


def _merge_parts(*, part_paths: list[Path], output_path: Path) -> int:
    by_key: dict[tuple[str, str, str, str, str, str, int], dict[str, Any]] = {}
    for part_path in part_paths:
        if not part_path.exists():
            continue
        with part_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                text = raw.strip()
                if not text:
                    continue
                row = json.loads(text)
                key = _row_key(row)
                if key not in by_key:
                    by_key[key] = row

    ordered_rows = [by_key[key] for key in sorted(by_key.keys())]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in ordered_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(ordered_rows)


def _load_row_keys(path: Path) -> set[tuple[str, str, str, str, str, str, int]]:
    keys: set[tuple[str, str, str, str, str, str, int]] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            text = raw.strip()
            if not text:
                continue
            row = json.loads(text)
            keys.add(_row_key(row))
    return keys


def _row_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str, int]:
    return (
        str(row.get("model_id", "")),
        str(row.get("task_id", "")),
        str(row.get("example_id", "")),
        str(row.get("template_id", "")),
        str(row.get("operator_name", "")),
        str(row.get("canon_policy", "")),
        int(row.get("placement_seed_offset", 0)),
    )


def _row_in_selected_subset(
    *,
    row: dict[str, Any],
    selected_example_ids: dict[str, set[str]],
    task_ids: list[str],
) -> bool:
    task_id = str(row.get("task_id"))
    if task_id not in task_ids:
        return False
    allowed = selected_example_ids.get(task_id, set())
    return str(row.get("example_id")) in allowed


def _csv_list(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace("\\", "__")


def _ablation_run_id(name: str, *, model_id: str, seed_offset: int | None = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    seed_suffix = f"_s{seed_offset}" if seed_offset is not None else ""
    return f"{ts}_{name}_{_model_slug(model_id)}{seed_suffix}"


if __name__ == "__main__":
    main()
