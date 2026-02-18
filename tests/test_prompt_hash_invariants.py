"""Prompt scaffold hash and scope extraction invariants."""

from __future__ import annotations

from ria.integrity.hashes import compute_prompt_hashes
from ria.ops.operators import apply_operator
from ria.prompts.templates import build_prompt, build_prompt_from_scope


def _sample_examples() -> dict[str, list[dict[str, object]]]:
    boolq_examples: list[dict[str, object]] = []
    arc_examples: list[dict[str, object]] = []
    mmlu_examples: list[dict[str, object]] = []

    for i in range(5):
        boolq_examples.append(
            {
                "task_id": "boolq",
                "dataset_index": i,
                "example_id": f"boolq:{i}",
                "passage": f"Passage {i} contains John's report and a long sentence for wrapping behavior.",
                "question": f'Is "claim-{i}" true?',
                "choices": None,
                "gold_label": "A" if i % 2 == 0 else "B",
                "subject": None,
            }
        )
        # Keep options constant across examples so we can test cross-example invariance.
        fixed_choices = ["Option alpha", "Option beta", "Option gamma", "Option delta"]
        arc_examples.append(
            {
                "task_id": "arc_challenge",
                "dataset_index": i,
                "example_id": f"arc_challenge:{i}",
                "passage": None,
                "question": f'The "quick-{i}" fox jumps over space.',
                "choices": fixed_choices,
                "gold_label": "A",
                "subject": None,
            }
        )
        mmlu_examples.append(
            {
                "task_id": "mmlu_subset",
                "dataset_index": i,
                "example_id": f"mmlu_subset:formal_logic:{i}",
                "passage": None,
                "question": f'In formal logic, does statement "{i}" imply proposition P-Q?',
                "choices": fixed_choices,
                "gold_label": "B",
                "subject": "formal_logic",
            }
        )

    return {
        "boolq": boolq_examples,
        "arc_challenge": arc_examples,
        "mmlu_subset": mmlu_examples,
    }


def _variant_bundles(task_id: str, example: dict[str, object], template_id: str) -> list[object]:
    clean = build_prompt(task_id=task_id, example=example, template_id=template_id)
    bundles = [clean]
    for op in ["O1", "O4"]:
        op_result = apply_operator(
            operator_name=op,
            scope_text=clean.scope_text,
            example_key={"task_id": task_id, "example_id": str(example["example_id"])},
        )
        bundles.append(
            build_prompt_from_scope(
                task_id=task_id,
                example=example,
                scope_text=op_result.scope_text,
                template_id=template_id,
            )
        )
    return bundles


def test_scope_extraction_matches_spec() -> None:
    samples = _sample_examples()

    boolq = build_prompt("boolq", samples["boolq"][0], template_id="A")
    passage = str(samples["boolq"][0]["passage"])
    question = str(samples["boolq"][0]["question"])
    assert boolq.scope_text == f"{passage}\n{question}"
    assert len(boolq.scope_spans_in_prompt) == 2
    p_start, p_end = boolq.scope_spans_in_prompt[0]
    q_start, q_end = boolq.scope_spans_in_prompt[1]
    assert boolq.prompt_text[p_start:p_end] == passage
    assert boolq.prompt_text[q_start:q_end] == question

    arc = build_prompt("arc_challenge", samples["arc_challenge"][0], template_id="A")
    arc_question = str(samples["arc_challenge"][0]["question"])
    assert arc.scope_text == arc_question
    assert len(arc.scope_spans_in_prompt) == 1
    start, end = arc.scope_spans_in_prompt[0]
    assert arc.prompt_text[start:end] == arc_question


def test_scaffold_hashes_stable_within_template_across_examples_and_variants() -> None:
    samples = _sample_examples()

    for task_id, examples in samples.items():
        for template_id in ["A", "B"]:
            option_hashes: set[str] = set()
            answer_hashes: set[str] = set()

            for example in examples:
                clean = build_prompt(task_id=task_id, example=example, template_id=template_id)
                clean_hashes = compute_prompt_hashes(
                    prompt_text=clean.prompt_text,
                    scaffold_bytes=clean.scaffold_bytes,
                    options_block_bytes=clean.options_block_bytes,
                    answer_marker_bytes=clean.answer_marker_bytes,
                )

                option_hashes.add(clean_hashes["options_block_sha256"])
                answer_hashes.add(clean_hashes["answer_marker_sha256"])

                for variant in _variant_bundles(task_id, example, template_id):
                    hashes = compute_prompt_hashes(
                        prompt_text=variant.prompt_text,
                        scaffold_bytes=variant.scaffold_bytes,
                        options_block_bytes=variant.options_block_bytes,
                        answer_marker_bytes=variant.answer_marker_bytes,
                    )
                    assert hashes["options_block_sha256"] == clean_hashes["options_block_sha256"]
                    assert hashes["answer_marker_sha256"] == clean_hashes["answer_marker_sha256"]

            assert len(option_hashes) == 1
            assert len(answer_hashes) == 1


def test_template_a_vs_b_scaffold_hash_differs_but_stays_stable() -> None:
    samples = _sample_examples()

    for task_id, examples in samples.items():
        for example in examples:
            a_clean = build_prompt(task_id=task_id, example=example, template_id="A")
            b_clean = build_prompt(task_id=task_id, example=example, template_id="B")

            a_hash = compute_prompt_hashes(
                prompt_text=a_clean.prompt_text,
                scaffold_bytes=a_clean.scaffold_bytes,
                options_block_bytes=a_clean.options_block_bytes,
                answer_marker_bytes=a_clean.answer_marker_bytes,
            )["prompt_scaffold_sha256"]
            b_hash = compute_prompt_hashes(
                prompt_text=b_clean.prompt_text,
                scaffold_bytes=b_clean.scaffold_bytes,
                options_block_bytes=b_clean.options_block_bytes,
                answer_marker_bytes=b_clean.answer_marker_bytes,
            )["prompt_scaffold_sha256"]

            assert a_hash != b_hash

            for variant in _variant_bundles(task_id, example, "A"):
                variant_hash = compute_prompt_hashes(
                    prompt_text=variant.prompt_text,
                    scaffold_bytes=variant.scaffold_bytes,
                    options_block_bytes=variant.options_block_bytes,
                    answer_marker_bytes=variant.answer_marker_bytes,
                )["prompt_scaffold_sha256"]
                assert variant_hash == a_hash

            for variant in _variant_bundles(task_id, example, "B"):
                variant_hash = compute_prompt_hashes(
                    prompt_text=variant.prompt_text,
                    scaffold_bytes=variant.scaffold_bytes,
                    options_block_bytes=variant.options_block_bytes,
                    answer_marker_bytes=variant.answer_marker_bytes,
                )["prompt_scaffold_sha256"]
                assert variant_hash == b_hash
