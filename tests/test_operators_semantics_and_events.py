"""Phase 03 operator, semantics, and event logging tests."""

from __future__ import annotations

from ria.gating.semantics import assert_or_report_semantic_invariance, check_semantics_invariance
from ria.integrity.hashes import compute_prompt_hashes
from ria.ops.operators import apply_operator
from ria.ops.registry import CORE_OPS
from ria.prompts.templates import build_prompt, build_prompt_from_scope


def _assert_event_contract(result: object) -> None:
    assert len(result.event_hist_20) == 20
    assert sum(result.event_hist_20) == result.event_count
    assert result.event_count == len(result.event_positions)
    assert len(result.event_positions_sample) <= 10
    assert result.event_positions_sample == sorted(result.event_positions_sample)


def test_all_core_ops_semantics_and_event_contracts() -> None:
    crafted = {
        "O1": "Don't stop believing, it's fine.",
        "O2": 'He said "hello" and then "goodbye".',
        "O3": "state-of-the-art methods improve well-being while -5 stays numeric.",
        "O4": "a b c d e f g h i j k l m n o p q r s t u v w x y z",
        "O5": "one two three four five six seven eight nine ten eleven twelve",
        "O6": (
            "This sentence is intentionally long to trigger soft wrap behavior near eighty "
            "characters while preserving semantic meaning in the question scope."
        ),
    }
    for op_name in CORE_OPS:
        scope = crafted[op_name]
        result = apply_operator(
            operator_name=op_name,
            scope_text=scope,
            example_key={"task_id": "boolq", "example_id": f"boolq:{op_name}"},
            placement_seed_offset=0,
        )
        ok, _reason = check_semantics_invariance(scope, result.scope_text)
        assert ok
        structured = assert_or_report_semantic_invariance(scope, result.scope_text)
        assert structured["ok"] is True
        assert structured["semantics_violation"] is False
        _assert_event_contract(result)


def test_quote_safety_gate_skips_o1_and_o2() -> None:
    scope = "```json\n{\"k\":\"v\"}\n```"
    for op_name in ["O1", "O2"]:
        result = apply_operator(
            operator_name=op_name,
            scope_text=scope,
            example_key={"task_id": "arc_challenge", "example_id": "arc_challenge:safety"},
            placement_seed_offset=0,
        )
        assert result.operator_applied is False
        assert result.skip_reason == "quote_safety_skip"
        assert result.event_count == 0
        assert result.event_positions == []
        _assert_event_contract(result)


def test_o4_o5_deterministic_for_same_seed() -> None:
    scope = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    for op_name in ["O4", "O5"]:
        first = apply_operator(
            operator_name=op_name,
            scope_text=scope,
            example_key={"task_id": "mmlu_subset", "example_id": "mmlu_subset:formal_logic:1"},
            placement_seed_offset=0,
        )
        second = apply_operator(
            operator_name=op_name,
            scope_text=scope,
            example_key={"task_id": "mmlu_subset", "example_id": "mmlu_subset:formal_logic:1"},
            placement_seed_offset=0,
        )
        assert first.scope_text == second.scope_text
        assert first.event_positions == second.event_positions


def test_core_ops_do_not_modify_prompt_scaffold_hashes() -> None:
    example = {
        "task_id": "arc_challenge",
        "dataset_index": 0,
        "example_id": "arc_challenge:0",
        "passage": None,
        "question": (
            'The "quick-brown" fox jumps over the lazy dog and this line is long enough to trigger '
            "soft wrapping behavior in O6 if needed."
        ),
        "choices": [
            "Option alpha",
            "Option beta",
            "Option gamma",
            "Option delta",
        ],
        "gold_label": "A",
        "subject": None,
    }
    clean = build_prompt(task_id="arc_challenge", example=example, template_id="A")
    clean_hashes = compute_prompt_hashes(
        prompt_text=clean.prompt_text,
        scaffold_bytes=clean.scaffold_bytes,
        options_block_bytes=clean.options_block_bytes,
        answer_marker_bytes=clean.answer_marker_bytes,
    )

    for op_name in CORE_OPS:
        result = apply_operator(
            operator_name=op_name,
            scope_text=clean.scope_text,
            example_key={"task_id": "arc_challenge", "example_id": example["example_id"]},
            placement_seed_offset=0,
        )
        variant = build_prompt_from_scope(
            task_id="arc_challenge",
            example=example,
            scope_text=result.scope_text,
            template_id="A",
        )
        variant_hashes = compute_prompt_hashes(
            prompt_text=variant.prompt_text,
            scaffold_bytes=variant.scaffold_bytes,
            options_block_bytes=variant.options_block_bytes,
            answer_marker_bytes=variant.answer_marker_bytes,
        )
        assert variant_hashes["options_block_sha256"] == clean_hashes["options_block_sha256"]
        assert variant_hashes["answer_marker_sha256"] == clean_hashes["answer_marker_sha256"]
