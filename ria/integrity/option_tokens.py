"""Per-model option tokenization metadata for deterministic scoring."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from ria.integrity.hashes import sha256_hex

OPTION_LABELS = ("A", "B", "C", "D")
OPTION_CONTINUATIONS: Mapping[str, str] = {
    "A": " A",
    "B": " B",
    "C": " C",
    "D": " D",
}


@dataclass(frozen=True)
class OptionTokenMetadata:
    """Serialized option token metadata."""

    model_id: str
    option_token_ids: dict[str, list[int]]
    option_token_lens: dict[str, int]
    option_token_len_equal: bool
    length_disparity: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "option_token_ids": self.option_token_ids,
            "option_token_lens": self.option_token_lens,
            "option_token_len_equal": self.option_token_len_equal,
            "length_disparity": self.length_disparity,
        }


def tokenize_option_continuations(
    tokenizer: object,
    continuations: Mapping[str, str] = OPTION_CONTINUATIONS,
) -> dict[str, list[int]]:
    """Tokenize option continuations (e.g., \" A\"..\" D\") without special tokens."""
    token_ids: dict[str, list[int]] = {}
    for label in OPTION_LABELS:
        text = str(continuations[label])
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        ids = encoded.get("input_ids")
        if not isinstance(ids, list):
            raise ValueError(f"Tokenizer did not return list input_ids for option {label}")
        token_ids[label] = [int(v) for v in ids]
    return token_ids


def build_option_token_metadata(
    model_id: str,
    tokenizer: object,
    continuations: Mapping[str, str] = OPTION_CONTINUATIONS,
) -> OptionTokenMetadata:
    """Build deterministic option-token metadata for one model."""
    token_ids = tokenize_option_continuations(tokenizer=tokenizer, continuations=continuations)
    lens = {label: len(token_ids[label]) for label in OPTION_LABELS}
    max_len = max(lens.values())
    min_len = min(lens.values())
    return OptionTokenMetadata(
        model_id=model_id,
        option_token_ids=token_ids,
        option_token_lens=lens,
        option_token_len_equal=(max_len == min_len),
        length_disparity=(max_len - min_len),
    )


def write_option_token_metadata(
    metadata: OptionTokenMetadata,
    output_root: str | Path = "outputs/metadata",
) -> Path:
    """Write metadata JSON to outputs/metadata/<model>/option_tokens.json."""
    root = Path(output_root)
    model_dir = root / metadata.model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "option_tokens.json"
    payload = metadata.as_dict()
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def read_option_token_metadata(path: str | Path) -> OptionTokenMetadata:
    """Read metadata JSON from disk."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return OptionTokenMetadata(
        model_id=str(payload["model_id"]),
        option_token_ids={k: [int(v) for v in vals] for k, vals in payload["option_token_ids"].items()},
        option_token_lens={k: int(v) for k, v in payload["option_token_lens"].items()},
        option_token_len_equal=bool(payload["option_token_len_equal"]),
        length_disparity=int(payload["length_disparity"]),
    )


def metadata_file_sha256(path: str | Path) -> str:
    """SHA256 helper for metadata stability checks."""
    return sha256_hex(Path(path).read_bytes())


def build_and_write_option_token_metadata(
    model_id: str,
    tokenizer: object,
    output_root: str | Path = "outputs/metadata",
) -> tuple[OptionTokenMetadata, Path]:
    """Convenience wrapper for build + write."""
    metadata = build_option_token_metadata(model_id=model_id, tokenizer=tokenizer)
    path = write_option_token_metadata(metadata=metadata, output_root=output_root)
    return metadata, path
