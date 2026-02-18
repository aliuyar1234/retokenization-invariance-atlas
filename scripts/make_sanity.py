"""Phase 04 sanity target: build per-model option token metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from ria.data.loaders import load_tasks_config
from ria.integrity.option_tokens import build_and_write_option_token_metadata
from scripts.make_slices import load_tokenizers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tasks.yaml", help="Path to tasks config.")
    parser.add_argument(
        "--output-root",
        default="outputs/metadata",
        help="Directory for option token metadata files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_tasks_config(args.config)
    models = list(cfg["models"])
    tokenizers = load_tokenizers(models)

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for model_id in models:
        metadata, path = build_and_write_option_token_metadata(
            model_id=model_id,
            tokenizer=tokenizers[model_id],
            output_root=output_root,
        )
        print(
            f"[make_sanity] wrote {path} "
            f"len_equal={metadata.option_token_len_equal} disparity={metadata.length_disparity}"
        )


if __name__ == "__main__":
    main()
