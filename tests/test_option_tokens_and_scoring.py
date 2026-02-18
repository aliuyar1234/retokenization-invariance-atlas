"""Phase 04 tests for option metadata and deterministic scoring."""

from __future__ import annotations

from pathlib import Path

from ria.integrity.option_tokens import (
    build_and_write_option_token_metadata,
    metadata_file_sha256,
)
from ria.scoring.logprob import choose_prediction, score_options


class DummyTokenizer:
    def __init__(self) -> None:
        self._special_map = {
            " A": [1],
            " B": [2],
            " C": [3, 30],
            " D": [4],
        }

    def __call__(
        self,
        text: str,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_token_type_ids: bool,
    ) -> dict[str, list[int]]:
        if text in self._special_map:
            ids = list(self._special_map[text])
        else:
            ids = [((ord(ch) % 11) + 5) for ch in text]
        if add_special_tokens:
            ids = [101] + ids + [102]
        return {"input_ids": ids}


class DeterministicDummyModel:
    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size

    def __call__(self, input_ids) -> dict[str, list[list[list[float]]]]:
        if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
            seq = input_ids[0]
        else:
            seq = input_ids
        logits: list[list[float]] = []
        for pos, token_id in enumerate(seq):
            base = (int(token_id) + pos) % self.vocab_size
            row = [-abs(i - base) for i in range(self.vocab_size)]
            logits.append(row)
        return {"logits": [logits]}


def test_option_token_metadata_files_exist_and_are_stable(tmp_path: Path) -> None:
    tokenizer = DummyTokenizer()
    model_ids = ["modelA", "modelB"]
    written_paths: list[Path] = []

    for model_id in model_ids:
        _meta, path = build_and_write_option_token_metadata(
            model_id=model_id,
            tokenizer=tokenizer,
            output_root=tmp_path,
        )
        written_paths.append(path)
        assert path.exists()

    first_hashes = {path: metadata_file_sha256(path) for path in written_paths}
    for model_id in model_ids:
        build_and_write_option_token_metadata(
            model_id=model_id,
            tokenizer=tokenizer,
            output_root=tmp_path,
        )
    second_hashes = {path: metadata_file_sha256(path) for path in written_paths}
    assert first_hashes == second_hashes


def test_scoring_is_deterministic_for_same_input() -> None:
    tokenizer = DummyTokenizer()
    model = DeterministicDummyModel(vocab_size=128)
    option_token_ids = {
        "A": [1, 2],
        "B": [3, 4],
        "C": [5, 6],
        "D": [7, 8],
    }
    prompt_text = "Deterministic prompt text for teacher forcing."

    first = score_options(
        model=model,
        tokenizer=tokenizer,
        prompt_text=prompt_text,
        option_token_ids=option_token_ids,
        labels=["A", "B", "C", "D"],
    )
    second = score_options(
        model=model,
        tokenizer=tokenizer,
        prompt_text=prompt_text,
        option_token_ids=option_token_ids,
        labels=["A", "B", "C", "D"],
    )

    assert first.pred_label == second.pred_label
    assert first.option_scores == second.option_scores
    first_rank = sorted(first.option_score_map.items(), key=lambda kv: kv[1], reverse=True)
    second_rank = sorted(second.option_score_map.items(), key=lambda kv: kv[1], reverse=True)
    assert [x[0] for x in first_rank] == [x[0] for x in second_rank]


def test_tie_break_uses_lexicographically_smallest_label() -> None:
    pred, top1, top2, margin = choose_prediction(
        {"B": 1.0, "A": 1.0 - 5e-7, "C": 0.2, "D": 0.1},
        tie_break_eps=1e-6,
    )
    assert pred == "A"
    assert top1 >= top2
    assert margin < 1e-6
