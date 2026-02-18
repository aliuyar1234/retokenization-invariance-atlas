"""Verify Phase 03 operator + semantics + event logging gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ria.data.loaders import load_task_candidates, load_tasks_config
from ria.gating.semantics import assert_or_report_semantic_invariance
from ria.integrity.hashes import compute_prompt_hashes
from ria.ops.operators import apply_operator
from ria.ops.registry import CORE_OPS
from ria.prompts.templates import build_prompt, build_prompt_from_scope


def main() -> int:
    os.environ.setdefault("USE_TORCH", "0")

    cfg = load_tasks_config("configs/tasks.yaml")
    global_seed = int(cfg.get("global_seed", 20260217))
    task_cfgs: dict[str, Any] = dict(cfg["tasks"])

    g1_fail = 0
    g2_fail = 0
    g3_fail = 0

    for task_id, task_cfg in task_cfgs.items():
        candidates, _drops = load_task_candidates(task_id, task_cfg, global_seed=global_seed)
        by_index = {example.dataset_index: example for example in candidates}
        slice_rows = json.loads(Path(f"slices/{task_id}.json").read_text(encoding="utf-8"))[:10]

        for row in slice_rows:
            example = by_index.get(int(row["dataset_index"]))
            if example is None:
                print(
                    f"[verify_phase03] missing example for task={task_id} "
                    f"dataset_index={row['dataset_index']}"
                )
                return 2

            clean_bundle = build_prompt(task_id=task_id, example=example, template_id="A")
            clean_hashes = compute_prompt_hashes(
                prompt_text=clean_bundle.prompt_text,
                scaffold_bytes=clean_bundle.scaffold_bytes,
                options_block_bytes=clean_bundle.options_block_bytes,
                answer_marker_bytes=clean_bundle.answer_marker_bytes,
            )

            for op_name in CORE_OPS:
                result = apply_operator(
                    operator_name=op_name,
                    scope_text=clean_bundle.scope_text,
                    example_key={"task_id": task_id, "example_id": example.example_id},
                    placement_seed_offset=0,
                )

                semantic = assert_or_report_semantic_invariance(
                    clean_scope=clean_bundle.scope_text,
                    variant_scope=result.scope_text,
                )
                if semantic["semantics_violation"] and result.operator_applied:
                    g1_fail += 1
                    print(
                        f"[verify_phase03] G1 semantics violation task={task_id} "
                        f"example_id={example.example_id} op={op_name} "
                        f"reason={semantic['violation_reason']}"
                    )
                if not result.operator_applied and not result.skip_reason:
                    g1_fail += 1
                    print(
                        f"[verify_phase03] G1 missing skip reason task={task_id} "
                        f"example_id={example.example_id} op={op_name}"
                    )

                if len(result.event_hist_20) != 20:
                    g2_fail += 1
                    print(
                        f"[verify_phase03] G2 bad hist length task={task_id} "
                        f"example_id={example.example_id} op={op_name}"
                    )
                if sum(result.event_hist_20) != result.event_count:
                    g2_fail += 1
                    print(
                        f"[verify_phase03] G2 hist sum mismatch task={task_id} "
                        f"example_id={example.example_id} op={op_name}"
                    )

                variant_bundle = build_prompt_from_scope(
                    task_id=task_id,
                    example=example,
                    scope_text=result.scope_text,
                    template_id="A",
                )
                variant_hashes = compute_prompt_hashes(
                    prompt_text=variant_bundle.prompt_text,
                    scaffold_bytes=variant_bundle.scaffold_bytes,
                    options_block_bytes=variant_bundle.options_block_bytes,
                    answer_marker_bytes=variant_bundle.answer_marker_bytes,
                )
                if variant_hashes["options_block_sha256"] != clean_hashes["options_block_sha256"]:
                    g3_fail += 1
                    print(
                        f"[verify_phase03] G3 options hash drift task={task_id} "
                        f"example_id={example.example_id} op={op_name}"
                    )
                if variant_hashes["answer_marker_sha256"] != clean_hashes["answer_marker_sha256"]:
                    g3_fail += 1
                    print(
                        f"[verify_phase03] G3 answer hash drift task={task_id} "
                        f"example_id={example.example_id} op={op_name}"
                    )

    print(f"[verify_phase03] g1_failures={g1_fail}")
    print(f"[verify_phase03] g2_failures={g2_fail}")
    print(f"[verify_phase03] g3_failures={g3_fail}")
    if g1_fail or g2_fail or g3_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
