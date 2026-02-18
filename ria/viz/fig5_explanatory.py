"""Fig5: Character edits vs token divergence explanatory plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.analysis.aggregate import spearman_rho
from ria.ops.registry import CORE_OPS
from ria.viz.common import add_footer, require_columns, save_figure

REQUIRED_COLUMNS = [
    "template_id",
    "canon_policy",
    "operator_name",
    "char_edit_rate_scope",
    "td_lcs_scope",
    "flip",
    "abs_delta_margin",
]


def render(
    per_example: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
) -> None:
    """Render Figure 5 to PDF and PNG."""
    require_columns(per_example, REQUIRED_COLUMNS, label="per_example.parquet")
    focus = per_example[
        (per_example["template_id"] == "A")
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
    ].copy()
    if focus.empty:
        raise ValueError("Fig5 requires CORE_OPS rows for template A / canon_policy=none.")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.0, 6.2))

    # Panel A: char edit rate vs TD_LCS_scope.
    hb = ax_a.hexbin(
        focus["char_edit_rate_scope"].astype(float),
        focus["td_lcs_scope"].astype(float),
        gridsize=42,
        mincnt=1,
        cmap="viridis",
    )
    ax_a.set_xlabel("char_edit_rate_scope")
    ax_a.set_ylabel("td_lcs_scope")
    ax_a.set_title("(A) Character edits vs TD (scope-only)")
    cbar = fig.colorbar(hb, ax=ax_a, shrink=0.88)
    cbar.set_label("count")

    # Panel B: binned TD -> flip and margin shift.
    bins = np.linspace(0.0, 1.0, 11)
    centers = (bins[:-1] + bins[1:]) / 2.0
    td = focus["td_lcs_scope"].astype(float).clip(0.0, 1.0).to_numpy()
    bin_ids = np.clip(np.digitize(td, bins, right=True) - 1, 0, 9)
    grouped = (
        pd.DataFrame(
            {
                "bin_id": bin_ids,
                "flip": focus["flip"].astype(float).to_numpy(),
                "abs_delta_margin": focus["abs_delta_margin"].astype(float).to_numpy(),
            }
        )
        .groupby("bin_id", sort=True)
        .mean(numeric_only=True)
    )
    idx = grouped.index.to_numpy(dtype=int)
    x = centers[idx]
    y_flip = grouped["flip"].to_numpy(dtype=float)
    y_margin = grouped["abs_delta_margin"].to_numpy(dtype=float)
    ax_b2 = ax_b.twinx()
    ax_b.plot(x, y_flip, marker="o", color="#d62728", linewidth=1.8, label="flip-rate")
    ax_b2.plot(x, y_margin, marker="s", color="#1f77b4", linestyle="--", linewidth=1.7, label="mean |Δmargin|")
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_xlabel("TD_LCS_scope bin center")
    ax_b.set_ylabel("Flip-rate")
    ax_b2.set_ylabel("Mean |Δmargin|")
    ax_b.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax_b.set_title("(B) TD explains instability better than raw char edits")

    rho_flip = float(spearman_rho(focus["td_lcs_scope"], focus["flip"]))
    rho_margin = float(spearman_rho(focus["td_lcs_scope"], focus["abs_delta_margin"]))
    ax_b.text(
        0.02,
        0.98,
        f"Spearman ρ(TD, flip)={rho_flip:.3f}\nSpearman ρ(TD, |Δmargin|)={rho_margin:.3f}",
        ha="left",
        va="top",
        transform=ax_b.transAxes,
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )

    fig.subplots_adjust(top=0.93, bottom=0.14, wspace=0.28)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)
