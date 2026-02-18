"""Verify Phase 01 slice gates on selected slices."""

from __future__ import annotations

import json
from pathlib import Path

from ria.data.loaders import load_task_candidates, load_tasks_config
from ria.gating.semantics import check_semantics_invariance
from ria.gating.truncation import max_option_len_tokens, would_truncate
from scripts.make_slices import build_required_variants, load_tokenizers


def main() -> int:
    cfg = load_tasks_config("configs/tasks.yaml")
    global_seed = int(cfg["global_seed"])
    models = list(cfg["models"])
    trunc_cfg = cfg.get("truncation", {})
    max_seq_len = int(trunc_cfg.get("max_seq_len", 1024))
    safety_margin = int(trunc_cfg.get("safety_margin", 32))

    tokenizers = load_tokenizers(models)
    max_option_lens = {model_id: max_option_len_tokens(tok) for model_id, tok in tokenizers.items()}

    semantics_violations = 0
    truncation_violations = 0
    checked_examples = 0

    for task_id, task_cfg in cfg["tasks"].items():
        candidates, _drops = load_task_candidates(task_id, task_cfg, global_seed=global_seed)
        index_map = {example.dataset_index: example for example in candidates}

        slice_rows = json.loads(Path(f"slices/{task_id}.json").read_text(encoding="utf-8"))
        for row in slice_rows:
            example = index_map.get(int(row["dataset_index"]))
            if example is None:
                print(
                    f"[verify_phase01] missing example for task={task_id} "
                    f"dataset_index={row['dataset_index']}"
                )
                return 2

            variants = build_required_variants(task_id, example, template_id="A")
            clean_scope = variants["CLEAN"].scope_text

            for variant_name, bundle in variants.items():
                ok, reason = check_semantics_invariance(clean_scope, bundle.scope_text)
                if not ok:
                    semantics_violations += 1
                    print(
                        f"[verify_phase01] semantics violation "
                        f"task={task_id} example_id={example.example_id} variant={variant_name} reason={reason}"
                    )

                for model_id in models:
                    tokenizer = tokenizers[model_id]
                    truncated, orig_len, kept_len, _suffix_hash = would_truncate(
                        tokenizer=tokenizer,
                        full_prompt_text=bundle.prompt_text,
                        max_option_len_tokens_value=max_option_lens[model_id],
                        max_seq_len=max_seq_len,
                        safety_margin=safety_margin,
                    )
                    if truncated:
                        truncation_violations += 1
                        print(
                            f"[verify_phase01] truncation violation task={task_id} "
                            f"example_id={example.example_id} variant={variant_name} model={model_id} "
                            f"orig_len={orig_len} allowed={kept_len}"
                        )

            checked_examples += 1

    print(f"[verify_phase01] checked_examples={checked_examples}")
    print(f"[verify_phase01] semantics_violations={semantics_violations}")
    print(f"[verify_phase01] truncation_violations={truncation_violations}")

    if semantics_violations or truncation_violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
