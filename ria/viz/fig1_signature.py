"""Fig1: TD-LCS signature curves (flip and margin erosion)."""

from __future__ import annotations

from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.ops.registry import CORE_OPS
from ria.viz.common import add_footer, require_columns, save_figure

REQUIRED_COLUMNS = [
    "model_id",
    "task_id",
    "template_id",
    "canon_policy",
    "operator_name",
    "operator_family",
    "td_lcs_scope",
    "flip",
    "abs_delta_margin",
]

FAMILY_COLORS = {
    "quotes": "#1f77b4",
    "dashes": "#2ca02c",
    "whitespace_inject": "#d62728",
    "wrap": "#ff7f0e",
}


def render(
    per_example: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
    model_order: list[str],
    task_order: list[str],
    family_order: list[str],
) -> None:
    """Render Figure 1 to PDF and PNG."""
    require_columns(per_example, REQUIRED_COLUMNS, label="per_example.parquet")
    focus = per_example[
        (per_example["template_id"] == "A")
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
        & (per_example["operator_family"].isin(family_order))
    ].copy()
    if focus.empty:
        raise ValueError("Fig1 requires non-empty CORE_OPS rows for template A / canon_policy=none.")

    bins = np.linspace(0.0, 1.0, 11)
    centers = (bins[:-1] + bins[1:]) / 2.0
    n_rows = max(1, len(model_order))
    n_cols = max(1, len(task_order))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.8 * n_cols, 4.1 * n_rows), squeeze=False)

    legend_handles: list[Line2D] = []
    for row_i, model_id in enumerate(model_order):
        for col_i, task_id in enumerate(task_order):
            ax = axes[row_i][col_i]
            ax2 = ax.twinx()
            cell = focus[(focus["model_id"] == model_id) & (focus["task_id"] == task_id)]
            if cell.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)
                ax.set_axis_off()
                ax2.set_axis_off()
                continue

            for family in family_order:
                fam = cell[cell["operator_family"] == family]
                if fam.empty:
                    continue
                td = fam["td_lcs_scope"].astype(float).clip(0.0, 1.0).to_numpy()
                bin_ids = np.clip(np.digitize(td, bins, right=True) - 1, 0, 9)
                grouped = (
                    pd.DataFrame(
                        {
                            "bin_id": bin_ids,
                            "flip": fam["flip"].astype(float).to_numpy(),
                            "abs_delta_margin": fam["abs_delta_margin"].astype(float).to_numpy(),
                        }
                    )
                    .groupby("bin_id", sort=True)
                    .mean(numeric_only=True)
                )
                if grouped.empty:
                    continue
                idx = grouped.index.to_numpy(dtype=int)
                x = centers[idx]
                y_flip = grouped["flip"].to_numpy(dtype=float)
                y_margin = grouped["abs_delta_margin"].to_numpy(dtype=float)
                color = FAMILY_COLORS.get(family, "#444444")
                (line,) = ax.plot(x, y_flip, marker="o", linewidth=1.8, color=color, label=family)
                ax2.plot(x, y_margin, linestyle="--", linewidth=1.6, color=color, alpha=0.85)
                if row_i == 0 and col_i == 0:
                    legend_handles.append(line)

            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_xlabel("TD_LCS_scope (binned)")
            ax.set_ylabel("Flip-rate")
            ax2.set_ylabel("Mean |Δmargin|")
            ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
            ax.set_title(f"{_compact_model(model_id)} | {task_id}")
            ax.tick_params(labelsize=9)
            ax2.tick_params(labelsize=8)

    if legend_handles:
        dashed = Line2D(
            [0],
            [0],
            color="#444444",
            linestyle="--",
            linewidth=1.6,
            label="Dashed = mean |Δmargin|",
        )
        fig.legend(
            handles=[*legend_handles, dashed],
            loc="upper center",
            ncol=max(2, len(legend_handles) + 1),
            frameon=False,
            fontsize=9,
        )
    fig.subplots_adjust(top=0.88, bottom=0.10)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _compact_model(model_id: str) -> str:
    if "gemma" in model_id.lower():
        return "Gemma-2-2B"
    if "llama" in model_id.lower():
        return "Llama-3-8B"
    return model_id
