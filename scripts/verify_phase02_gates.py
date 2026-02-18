"""Verify Phase 02 prompt/scaffold integrity gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ria.data.loaders import load_task_candidates, load_tasks_config
from ria.integrity.hashes import compute_prompt_hashes
from ria.ops.operators import apply_operator
from ria.prompts.templates import build_prompt, build_prompt_from_scope


def main() -> int:
    os.environ.setdefault("USE_TORCH", "0")

    cfg = load_tasks_config("configs/tasks.yaml")
    global_seed = int(cfg.get("global_seed", 20260217))
    task_cfgs: dict[str, Any] = dict(cfg["tasks"])

    p02_g1_failures = 0
    p02_g2_failures = 0

    for task_id, task_cfg in task_cfgs.items():
        candidates, _drops = load_task_candidates(task_id, task_cfg, global_seed=global_seed)
        by_index = {example.dataset_index: example for example in candidates}

        slice_rows = json.loads(Path(f"slices/{task_id}.json").read_text(encoding="utf-8"))
        sample_rows = slice_rows[:5]

        for template_id in ["A", "B"]:
            example_level_option_hashes: set[str] = set()
            answer_hashes: set[str] = set()

            for row in sample_rows:
                example = by_index.get(int(row["dataset_index"]))
                if example is None:
                    print(
                        f"[verify_phase02] missing example task={task_id} "
                        f"dataset_index={row['dataset_index']}"
                    )
                    return 2

                clean = build_prompt(task_id=task_id, example=example, template_id=template_id)

                if task_id == "boolq":
                    expected_scope = f"{example.passage}\n{example.question}"
                    if clean.scope_text != expected_scope:
                        p02_g2_failures += 1
                        print(
                            f"[verify_phase02] scope mismatch task={task_id} template={template_id} "
                            f"example_id={example.example_id}"
                        )
                else:
                    expected_scope = str(example.question)
                    if clean.scope_text != expected_scope:
                        p02_g2_failures += 1
                        print(
                            f"[verify_phase02] scope mismatch task={task_id} template={template_id} "
                            f"example_id={example.example_id}"
                        )

                base = compute_prompt_hashes(
                    prompt_text=clean.prompt_text,
                    scaffold_bytes=clean.scaffold_bytes,
                    options_block_bytes=clean.options_block_bytes,
                    answer_marker_bytes=clean.answer_marker_bytes,
                )
                answer_hashes.add(base["answer_marker_sha256"])

                # BoolQ options are fixed across examples; MCQ options vary per example.
                if task_id == "boolq":
                    example_level_option_hashes.add(base["options_block_sha256"])

                for op in ["O1", "O4"]:
                    op_result = apply_operator(
                        operator_name=op,
                        scope_text=clean.scope_text,
                        example_key={"task_id": task_id, "example_id": example.example_id},
                    )
                    variant = build_prompt_from_scope(
                        task_id=task_id,
                        example=example,
                        scope_text=op_result.scope_text,
                        template_id=template_id,
                    )
                    variant_hashes = compute_prompt_hashes(
                        prompt_text=variant.prompt_text,
                        scaffold_bytes=variant.scaffold_bytes,
                        options_block_bytes=variant.options_block_bytes,
                        answer_marker_bytes=variant.answer_marker_bytes,
                    )
                    if variant_hashes["options_block_sha256"] != base["options_block_sha256"]:
                        p02_g1_failures += 1
                        print(
                            f"[verify_phase02] options hash drift task={task_id} "
                            f"template={template_id} example_id={example.example_id} op={op}"
                        )
                    if variant_hashes["answer_marker_sha256"] != base["answer_marker_sha256"]:
                        p02_g1_failures += 1
                        print(
                            f"[verify_phase02] answer hash drift task={task_id} "
                            f"template={template_id} example_id={example.example_id} op={op}"
                        )

            if len(answer_hashes) != 1:
                p02_g1_failures += 1
                print(
                    f"[verify_phase02] answer marker not invariant across sampled examples "
                    f"task={task_id} template={template_id}"
                )
            if task_id == "boolq" and len(example_level_option_hashes) != 1:
                p02_g1_failures += 1
                print(
                    f"[verify_phase02] boolq options block not invariant across sampled examples "
                    f"template={template_id}"
                )

    print(f"[verify_phase02] p02_g1_failures={p02_g1_failures}")
    print(f"[verify_phase02] p02_g2_failures={p02_g2_failures}")
    if p02_g1_failures or p02_g2_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
