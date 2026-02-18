"""Fig7: Optional hotspot map from logged event bins (no extra inference)."""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.ops.registry import CORE_OPS, OPERATOR_FAMILIES
from ria.viz.common import add_footer, require_columns, save_figure

REQUIRED_COLUMNS = [
    "model_id",
    "task_id",
    "template_id",
    "canon_policy",
    "operator_name",
    "operator_family",
    "event_hist_20",
    "flip",
]


def render(
    per_example: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
    model_order: list[str],
    task_order: list[str],
) -> None:
    """Render Figure 7 to PDF and PNG."""
    require_columns(per_example, REQUIRED_COLUMNS, label="per_example.parquet")
    family_order = list(OPERATOR_FAMILIES.keys())
    focus = per_example[
        (per_example["template_id"] == "A")
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
        & (per_example["operator_family"].isin(family_order))
    ].copy()
    if focus.empty:
        raise ValueError("Fig7 requires CORE_OPS rows for template A / canon_policy=none.")

    focus["event_hist_20_norm"] = focus["event_hist_20"].map(_coerce_hist20)
    n_rows = max(1, len(model_order))
    n_cols = max(1, len(task_order))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.7 * n_cols, 2.8 * n_rows), squeeze=False)
    image = None
    for i, model_id in enumerate(model_order):
        for j, task_id in enumerate(task_order):
            ax = axes[i][j]
            chunk = focus[(focus["model_id"] == model_id) & (focus["task_id"] == task_id)]
            if chunk.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_axis_off()
                continue
            matrix = np.full((len(family_order), 20), np.nan, dtype=float)
            for f_idx, family in enumerate(family_order):
                fam = chunk[chunk["operator_family"] == family]
                if fam.empty:
                    continue
                hists = np.stack(fam["event_hist_20_norm"].to_numpy())
                flips = fam["flip"].astype(float).to_numpy()
                for b in range(20):
                    present = hists[:, b] > 0
                    if present.any():
                        matrix[f_idx, b] = float(np.mean(flips[present]))
            image = ax.imshow(matrix, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks([0, 5, 10, 15, 19], labels=["0", "5", "10", "15", "19"])
            ax.set_yticks(np.arange(len(family_order)), labels=family_order)
            ax.set_xlabel("event_hist_20 bin")
            ax.set_title(f"{_compact_model(model_id)} | {task_id}")
            if j == 0:
                ax.set_ylabel("operator_family")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.9, pad=0.01)
        cbar.set_label("flip_rate | event_present_in_bin")
    fig.suptitle("Fig7 (Optional): Boundary hotspot map from logged event bins", fontsize=12.5)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _coerce_hist20(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value.astype(int).reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=int).reshape(-1)
    elif isinstance(value, str):
        parsed = ast.literal_eval(value)
        arr = np.asarray(parsed, dtype=int).reshape(-1)
    else:
        raise ValueError(f"Unsupported event_hist_20 type: {type(value)!r}")
    if arr.size != 20:
        raise ValueError(f"event_hist_20 must have length 20, got {arr.size}")
    return arr


def _compact_model(model_id: str) -> str:
    if "gemma" in model_id.lower():
        return "Gemma-2-2B"
    if "llama" in model_id.lower():
        return "Llama-3-8B"
    return model_id
