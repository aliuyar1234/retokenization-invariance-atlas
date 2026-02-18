"""No-truncation gate utilities."""

from __future__ import annotations

from typing import Sequence

from ria.integrity.hashes import sha256_uint32_list

DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_SAFETY_MARGIN = 32
DEFAULT_OPTIONS = (" A", " B", " C", " D")


def tokenize_ids(tokenizer: object, text: str, add_special_tokens: bool) -> list[int]:
    """Tokenize with HF-style tokenizers and return token IDs."""
    encoded = tokenizer(
        text,
        add_special_tokens=add_special_tokens,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = encoded.get("input_ids")
    if not isinstance(ids, list):
        raise ValueError("Tokenizer did not return list input_ids")
    return [int(v) for v in ids]


def max_option_len_tokens(tokenizer: object, options: Sequence[str] = DEFAULT_OPTIONS) -> int:
    """Return maximum token length across option continuations."""
    lengths = [len(tokenize_ids(tokenizer, option, add_special_tokens=False)) for option in options]
    return max(lengths) if lengths else 0


def would_truncate(
    tokenizer: object,
    full_prompt_text: str,
    max_option_len_tokens_value: int,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    safety_margin: int = DEFAULT_SAFETY_MARGIN,
) -> tuple[bool, int, int, str]:
    """Evaluate no-truncation gate for a prompt."""
    prompt_ids = tokenize_ids(tokenizer, full_prompt_text, add_special_tokens=True)
    orig_len = len(prompt_ids)
    allowed_prompt_len = max_seq_len - safety_margin - max_option_len_tokens_value

    if orig_len <= allowed_prompt_len:
        return False, orig_len, orig_len, ""

    dropped_suffix = prompt_ids[allowed_prompt_len:]
    suffix_hash = sha256_uint32_list(dropped_suffix)
    return True, orig_len, allowed_prompt_len, suffix_hash
