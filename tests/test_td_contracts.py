"""Phase 04 TD metric contract tests."""

from __future__ import annotations

from ria.integrity.hashes import compute_prompt_hashes
from ria.metrics.td import (
    char_edit_rate_scope,
    compute_td_metrics,
    td_edit_scope,
    td_lcs_scope,
)
from ria.prompts.templates import build_prompt


class CharTokenizer:
    def __call__(
        self,
        text: str,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_token_type_ids: bool,
    ) -> dict[str, list[int]]:
        ids = [ord(ch) for ch in text]
        if add_special_tokens:
            ids = [1] + ids + [2]
        return {"input_ids": ids}


def test_td_is_zero_for_identical_scope_inputs() -> None:
    tok = CharTokenizer()
    text = "alpha beta gamma"
    assert td_lcs_scope(text, text, tok) == 0.0
    assert td_edit_scope(text, text, tok) == 0.0
    assert char_edit_rate_scope(text, text) == 0.0


def test_td_range_and_symmetry() -> None:
    tok = CharTokenizer()
    a = "retokenization test A"
    b = "retokenization test B with edits"

    lcs_ab = td_lcs_scope(a, b, tok)
    lcs_ba = td_lcs_scope(b, a, tok)
    edit_ab = td_edit_scope(a, b, tok)
    edit_ba = td_edit_scope(b, a, tok)

    assert 0.0 <= lcs_ab <= 1.0
    assert 0.0 <= edit_ab <= 1.0
    assert lcs_ab == lcs_ba
    assert edit_ab == edit_ba


def test_td_scope_only_independent_of_prompt_scaffold() -> None:
    tok = CharTokenizer()
    example = {
        "task_id": "arc_challenge",
        "dataset_index": 1,
        "example_id": "arc_challenge:1",
        "passage": None,
        "question": "What object rolls farther down the ramp?",
        "choices": ["A", "B", "C", "D"],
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
    assert hashes_a["prompt_scaffold_sha256"] != hashes_b["prompt_scaffold_sha256"]

    metrics = compute_td_metrics(prompt_a.scope_text, prompt_b.scope_text, tok)
    assert metrics["td_lcs_scope"] == 0.0
    assert metrics["td_edit_scope"] == 0.0
