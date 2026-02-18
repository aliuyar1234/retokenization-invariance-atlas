"""Canonicalization policies used by mitigation and slice prechecks."""

from __future__ import annotations

import unicodedata

_INVISIBLES = ("\u200b", "\u200c", "\u200d", "\ufeff")


def canon_min(scope: str) -> str:
    """Minimal canonicalization policy (normative)."""
    text = unicodedata.normalize("NFC", scope)
    for invisible in _INVISIBLES:
        text = text.replace(invisible, "")
    text = text.replace("\u00a0", " ")
    text = text.replace("\t", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip()


def canon_full(scope: str) -> str:
    """Full canonicalization policy (normative)."""
    text = canon_min(scope)
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2212", "-")
    return text
