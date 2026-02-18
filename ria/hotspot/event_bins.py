"""Event-position binning helpers for hotspot analysis and logging."""

from __future__ import annotations

import math
from typing import Iterable


def pos_to_bin(position: int, scope_len: int) -> int:
    """Map one pre-transform char index to a percentile bin in [0, 19]."""
    if scope_len <= 1:
        return 0
    p = position / (scope_len - 1)
    bucket = int(math.floor(p * 20))
    if bucket < 0:
        return 0
    if bucket > 19:
        return 19
    return bucket


def make_event_hist_20(event_positions: Iterable[int], scope_len: int) -> list[int]:
    """Build a 20-bin histogram from event positions."""
    hist = [0] * 20
    for pos in event_positions:
        hist[pos_to_bin(int(pos), scope_len)] += 1
    return hist


def event_positions_sample(event_positions: Iterable[int], limit: int = 10) -> list[int]:
    """Return a deterministic sample (sorted prefix) of event positions."""
    positions = sorted(int(pos) for pos in event_positions)
    return positions[: max(0, limit)]
