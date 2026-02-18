"""Semantics-preserving canonicalization gate for scope text."""

from __future__ import annotations

import unicodedata

from ria.integrity.hashes import sha256_hex

_INVISIBLES = ("\u200b", "\u200c", "\u200d", "\ufeff")
_CURLY_QUOTES = {
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
}
_DASHES = {
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}


def semcanon(scope_text: str) -> str:
    """Canonicalize text for semantics-invariance checks (normative order)."""
    text = unicodedata.normalize("NFC", scope_text)

    for invisible in _INVISIBLES:
        text = text.replace(invisible, "")

    for src, dst in _CURLY_QUOTES.items():
        text = text.replace(src, dst)

    for src, dst in _DASHES.items():
        text = text.replace(src, dst)

    text = text.replace("\u00a0", " ")
    text = text.replace("\t", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")

    text = " ".join(text.split())
    return text.strip()


def check_semantics_invariance(clean_scope: str, variant_scope: str) -> tuple[bool, str]:
    """Return (ok, reason) for the semantics gate."""
    clean = semcanon(clean_scope)
    variant = semcanon(variant_scope)
    if clean == variant:
        return True, "ok"
    return (
        False,
        (
            "semcanon_mismatch:"
            f" clean_sha256={sha256_hex(clean.encode('utf-8'))}"
            f" variant_sha256={sha256_hex(variant.encode('utf-8'))}"
        ),
    )


def assert_or_report_semantic_invariance(clean_scope: str, variant_scope: str) -> dict[str, str | bool | None]:
    """Return structured invariance status and hashes for logging."""
    clean = semcanon(clean_scope)
    variant = semcanon(variant_scope)
    clean_hash = sha256_hex(clean.encode("utf-8"))
    variant_hash = sha256_hex(variant.encode("utf-8"))
    if clean == variant:
        return {
            "ok": True,
            "semantics_violation": False,
            "violation_reason": None,
            "scope_clean_semcanon_sha256": clean_hash,
            "scope_variant_semcanon_sha256": variant_hash,
        }
    return {
        "ok": False,
        "semantics_violation": True,
        "violation_reason": (
            "semcanon_mismatch:"
            f" clean_sha256={clean_hash}"
            f" variant_sha256={variant_hash}"
        ),
        "scope_clean_semcanon_sha256": clean_hash,
        "scope_variant_semcanon_sha256": variant_hash,
    }
