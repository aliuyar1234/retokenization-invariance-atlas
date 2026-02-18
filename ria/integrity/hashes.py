"""Deterministic hashing and seed derivation utilities for RIA."""

from __future__ import annotations

import hashlib
import struct

GLOBAL_SEED = 20260217


def sha256_hex(data: bytes) -> str:
    """Return lowercase SHA256 hex digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def hash_text_sha256(text: str) -> str:
    """Return SHA256 digest for UTF-8 text."""
    return sha256_hex(text.encode("utf-8"))


def compute_prompt_hashes(
    prompt_text: str,
    scaffold_bytes: bytes,
    options_block_bytes: bytes,
    answer_marker_bytes: bytes,
) -> dict[str, str]:
    """Compute schema-aligned prompt and scaffold hashes."""
    return {
        "prompt_sha256": hash_text_sha256(prompt_text),
        "prompt_scaffold_sha256": sha256_hex(scaffold_bytes),
        "options_block_sha256": sha256_hex(options_block_bytes),
        "answer_marker_sha256": sha256_hex(answer_marker_bytes),
    }


def stable_hash32(text: str) -> int:
    """Stable uint32 hash from the first 4 bytes of SHA256(text), big-endian."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[0:4], byteorder="big", signed=False)


def seed_for_task(task_id: str, global_seed: int = GLOBAL_SEED) -> int:
    """Deterministic task seed as defined in docs/design/pseudocode.md §1."""
    return global_seed ^ stable_hash32(f"task|{task_id}")


def seed_for_subject(subject: str, global_seed: int = GLOBAL_SEED) -> int:
    """Deterministic subject seed as defined in docs/design/pseudocode.md §1."""
    return global_seed ^ stable_hash32(f"subject|{subject}")


def seed_for_operator(
    example_id: str,
    task_id: str,
    operator_name: str,
    placement_seed_offset: int = 0,
    global_seed: int = GLOBAL_SEED,
) -> int:
    """Deterministic operator-placement seed as defined in pseudocode §1.2."""
    base = stable_hash32(f"op|{task_id}|{example_id}|{operator_name}")
    return (global_seed ^ base ^ placement_seed_offset) % (2**32)


def sha256_uint32_list(values: list[int]) -> str:
    """SHA256 over a uint32 big-endian byte stream."""
    packed = b"".join(struct.pack(">I", value & 0xFFFFFFFF) for value in values)
    return sha256_hex(packed)


def sha256_sorted_example_ids(example_ids: list[str]) -> str:
    """SHA256 over newline-joined sorted example IDs (normative slice checksum)."""
    joined = "\n".join(sorted(example_ids)).encode("utf-8")
    return sha256_hex(joined)
