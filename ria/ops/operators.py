"""Scope-only operator implementations for O1..O6."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
from typing import Any, Callable, Mapping

from ria.hotspot.event_bins import event_positions_sample, make_event_hist_20
from ria.integrity.hashes import seed_for_operator

_QUOTE_SAFETY_RE = re.compile(r"```|<[^>]+>|\{\s*\"|:\s*\"|print\(|function\(")
_INWORD_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z])")
_INWORD_HYPHEN_RE = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")


@dataclass(frozen=True)
class OperatorEvents:
    """Event metadata emitted by one operator application."""

    event_positions: list[int]
    event_positions_sample: list[int]
    event_count: int
    event_hist_20: list[int]
    skip_reason: str | None


@dataclass(frozen=True)
class OperatorResult:
    """Operator transform result with compatibility helpers."""

    scope_text_variant: str
    operator_applied: bool
    events: OperatorEvents

    @property
    def scope_text(self) -> str:
        """Backwards-compatible alias used in earlier phases."""
        return self.scope_text_variant

    @property
    def event_positions(self) -> list[int]:
        return self.events.event_positions

    @property
    def event_positions_sample(self) -> list[int]:
        return self.events.event_positions_sample

    @property
    def event_count(self) -> int:
        return self.events.event_count

    @property
    def event_hist_20(self) -> list[int]:
        return self.events.event_hist_20

    @property
    def skip_reason(self) -> str | None:
        return self.events.skip_reason


def apply_operator(
    operator_name: str,
    scope_text: str,
    example_key: Mapping[str, Any] | str,
    placement_seed_offset: int = 0,
) -> OperatorResult:
    """Apply one operator to scope text with deterministic placement."""
    task_id, example_id = _parse_example_key(example_key)
    seed = seed_for_operator(
        example_id=example_id,
        task_id=task_id,
        operator_name=operator_name,
        placement_seed_offset=placement_seed_offset,
    )

    transform = OPERATOR_IMPLS.get(operator_name)
    if transform is None:
        raise ValueError(f"Unsupported operator: {operator_name}")

    transformed, positions, skip_reason = transform(scope_text, seed)
    sorted_positions = sorted(int(pos) for pos in positions)
    events = OperatorEvents(
        event_positions=sorted_positions,
        event_positions_sample=event_positions_sample(sorted_positions, limit=10),
        event_count=len(sorted_positions),
        event_hist_20=make_event_hist_20(sorted_positions, len(scope_text)),
        skip_reason=skip_reason,
    )
    return OperatorResult(
        scope_text_variant=transformed,
        operator_applied=events.event_count > 0,
        events=events,
    )


def quote_safety_skip(scope: str) -> bool:
    """Safety gate used by quote operators O1/O2."""
    return _QUOTE_SAFETY_RE.search(scope) is not None


def _o1_curly_apostrophe(scope: str, _seed: int) -> tuple[str, list[int], str | None]:
    if quote_safety_skip(scope):
        return scope, [], "quote_safety_skip"

    chars = list(scope)
    positions = [match.start() for match in _INWORD_APOSTROPHE_RE.finditer(scope)]
    for pos in positions:
        chars[pos] = "\u2019"
    if not positions:
        return scope, [], "no_inword_apostrophes"
    return "".join(chars), positions, None


def _o2_curly_double_quote(scope: str, _seed: int) -> tuple[str, list[int], str | None]:
    if quote_safety_skip(scope):
        return scope, [], "quote_safety_skip"

    chars = list(scope)
    positions: list[int] = []
    for idx, ch in enumerate(chars):
        if ch == '"':
            chars[idx] = "\u201d"
            positions.append(idx)
    if not positions:
        return scope, [], "no_ascii_double_quotes"
    return "".join(chars), positions, None


def _o3_hyphen_to_endash(scope: str, _seed: int) -> tuple[str, list[int], str | None]:
    chars = list(scope)
    positions: list[int] = []
    for match in _INWORD_HYPHEN_RE.finditer(scope):
        pos = match.start()
        if _is_numeric_minus_context(scope, pos):
            continue
        chars[pos] = "\u2013"
        positions.append(pos)
    if not positions:
        return scope, [], "no_inword_hyphens"
    return "".join(chars), positions, None


def _o4_nbsp_inject(scope: str, seed: int) -> tuple[str, list[int], str | None]:
    return _inject_whitespace(scope, p=0.30, replacement_char="\u00a0", seed=seed)


def _o5_tab_inject(scope: str, seed: int) -> tuple[str, list[int], str | None]:
    return _inject_whitespace(scope, p=0.10, replacement_char="\t", seed=seed)


def _o6_soft_wrap_80(scope: str, _seed: int) -> tuple[str, list[int], str | None]:
    chars = list(scope)
    line_start = 0
    last_breakable_space: int | None = None
    positions: list[int] = []

    for i, ch in enumerate(scope):
        if ch == " ":
            last_breakable_space = i
        if ch == "\n":
            line_start = i + 1
            last_breakable_space = None
            continue
        if (i - line_start) >= 80 and last_breakable_space is not None:
            chars[last_breakable_space] = "\n"
            positions.append(last_breakable_space)
            line_start = last_breakable_space + 1
            last_breakable_space = None

    if not positions:
        return scope, [], "no_soft_wrap_points"
    return "".join(chars), positions, None


OPERATOR_IMPLS: dict[str, Callable[[str, int], tuple[str, list[int], str | None]]] = {
    "O1": _o1_curly_apostrophe,
    "O2": _o2_curly_double_quote,
    "O3": _o3_hyphen_to_endash,
    "O4": _o4_nbsp_inject,
    "O5": _o5_tab_inject,
    "O6": _o6_soft_wrap_80,
}


def _is_numeric_minus_context(scope: str, pos: int) -> bool:
    if pos < 0 or pos >= len(scope):
        return False
    next_is_digit = (pos + 1) < len(scope) and scope[pos + 1].isdigit()
    prev_is_start_or_space = pos == 0 or scope[pos - 1].isspace()
    return prev_is_start_or_space and next_is_digit


def _eligible_space_indices(scope: str) -> list[int]:
    idxs: list[int] = []
    for i, ch in enumerate(scope):
        if ch != " ":
            continue
        if i == 0:
            continue
        if scope[i - 1] == "\n":
            continue
        if scope[i - 1] == " ":
            continue
        if (i + 1) < len(scope) and scope[i + 1] == " ":
            continue
        idxs.append(i)
    return idxs


def _inject_whitespace(
    scope: str,
    p: float,
    replacement_char: str,
    seed: int,
) -> tuple[str, list[int], str | None]:
    idxs = _eligible_space_indices(scope)
    if not idxs:
        return scope, [], "no_eligible_spaces"

    k = int(math.floor(p * len(idxs)))
    if k <= 0:
        return scope, [], "zero_selected_events"

    rng = random.Random(seed)
    chosen = sorted(rng.sample(idxs, k))
    chars = list(scope)
    for idx in chosen:
        chars[idx] = replacement_char
    return "".join(chars), chosen, None


def _parse_example_key(example_key: Mapping[str, Any] | str) -> tuple[str, str]:
    if isinstance(example_key, Mapping):
        task_id = str(example_key.get("task_id", "unknown_task"))
        example_id = str(example_key.get("example_id", "unknown_example"))
        return task_id, example_id

    raw = str(example_key)
    if "|" in raw:
        task_id, example_id = raw.split("|", maxsplit=1)
        return task_id, example_id
    return "unknown_task", raw
