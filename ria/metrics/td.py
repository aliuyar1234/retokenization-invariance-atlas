"""Tokenization divergence metrics on scope-only text."""

from __future__ import annotations

from typing import Any, Sequence


def tokenize_scope_tokens(tokenizer: object, scope_text: str) -> list[int]:
    """Tokenize scope text without special tokens."""
    encoded = tokenizer(
        scope_text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = encoded.get("input_ids")
    if not isinstance(ids, list):
        raise ValueError("Tokenizer did not return list input_ids")
    return [int(v) for v in ids]


def td_lcs_scope(clean_scope: str, variant_scope: str, tokenizer: object) -> float:
    """Compute primary LCS-based token divergence TD in [0, 1]."""
    a = tokenize_scope_tokens(tokenizer, clean_scope)
    b = tokenize_scope_tokens(tokenizer, variant_scope)
    return td_lcs_scope_from_tokens(a, b)


def td_edit_scope(clean_scope: str, variant_scope: str, tokenizer: object) -> float:
    """Compute secondary edit-distance token divergence TD in [0, 1]."""
    a = tokenize_scope_tokens(tokenizer, clean_scope)
    b = tokenize_scope_tokens(tokenizer, variant_scope)
    return td_edit_scope_from_tokens(a, b)


def td_lcs_scope_from_tokens(a: Sequence[int], b: Sequence[int]) -> float:
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    l = lcs_length(a, b)
    return _clamp01(1.0 - (l / denom))


def td_edit_scope_from_tokens(a: Sequence[int], b: Sequence[int]) -> float:
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    e = edit_distance(a, b)
    return _clamp01(e / denom)


def char_edit_rate_scope(clean_scope: str, variant_scope: str) -> float:
    """Character-level normalized edit rate in [0, 1]."""
    denom = max(len(clean_scope), len(variant_scope))
    if denom == 0:
        return 0.0
    return _clamp01(edit_distance(clean_scope, variant_scope) / denom)


def compute_td_metrics(clean_scope: str, variant_scope: str, tokenizer: object) -> dict[str, float]:
    """Compute all TD-related scope metrics used by logs."""
    td_lcs = td_lcs_scope(clean_scope, variant_scope, tokenizer)
    td_edit = td_edit_scope(clean_scope, variant_scope, tokenizer)
    char_edit = char_edit_rate_scope(clean_scope, variant_scope)
    return {
        "td_lcs_scope": td_lcs,
        "td_edit_scope": td_edit,
        "char_edit_rate_scope": char_edit,
    }


def lcs_length(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Dynamic-programming LCS length with O(min(n,m)) memory."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        short = a
        long = b
    else:
        short = b
        long = a

    prev = [0] * (len(short) + 1)
    curr = [0] * (len(short) + 1)
    for x in long:
        for j, y in enumerate(short, start=1):
            if x == y:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev
    return prev[-1]


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein edit distance with O(min(n,m)) memory."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        short = a
        long = b
    else:
        short = b
        long = a

    prev = list(range(len(short) + 1))
    curr = [0] * (len(short) + 1)
    for i, x in enumerate(long, start=1):
        curr[0] = i
        for j, y in enumerate(short, start=1):
            cost = 0 if x == y else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[-1]


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)
