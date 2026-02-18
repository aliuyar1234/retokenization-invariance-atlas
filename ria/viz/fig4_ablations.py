"""Fig4: Ablation matrix (template, placement, length, scoring)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.ops.registry import CORE_OPS
from ria.viz.common import add_footer, require_columns, save_figure

REQ_ABLATIONS = ["ablation_name", "model_id", "task_id", "operator_name", "metric", "value"]
REQ_PER_EXAMPLE = [
    "template_id",
    "canon_policy",
    "operator_name",
    "operator_family",
    "orig_prompt_len_tokens",
    "correct",
    "clean_correct",
]


def render(
    ablations: pd.DataFrame,
    per_example: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
) -> None:
    """Render Figure 4 to PDF and PNG."""
    require_columns(ablations, REQ_ABLATIONS, label="ablations.csv")
    require_columns(per_example, REQ_PER_EXAMPLE, label="per_example.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    _panel_template_dependence(ax_a, ablations)
    _panel_placement(ax_b, ablations)
    _panel_length(ax_c, per_example)
    _panel_scoring(ax_d, ablations)

    fig.subplots_adjust(top=0.95, bottom=0.10, wspace=0.32, hspace=0.32)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _panel_template_dependence(ax: plt.Axes, ablations: pd.DataFrame) -> None:
    rows = ablations[
        (ablations["ablation_name"] == "template_dependence")
        & (ablations["metric"] == "rank_spearman_rho_delta_acc_pp")
    ].copy()
    if rows.empty:
        ax.text(0.5, 0.5, "Template dependence rows unavailable", ha="center", va="center")
        ax.set_axis_off()
        return
    rows["label"] = rows["model_id"].astype(str).str.replace(".*/", "", regex=True) + "\n" + rows["task_id"].astype(str)
    rows = rows.sort_values(["model_id", "task_id"])
    x = np.arange(len(rows))
    y = rows["value"].astype(float).to_numpy()
    ax.bar(x, y, color="#5b8ff9")
    ax.axhline(0.75, color="#2ca02c", linestyle="--", linewidth=1.2, label="Median pass ≥ 0.75")
    ax.axhline(0.50, color="#ff7f0e", linestyle=":", linewidth=1.2, label="Min pass ≥ 0.50")
    ax.set_xticks(x, rows["label"], rotation=30, ha="right")
    ax.set_ylabel("Spearman ρ (A vs B operator ranks)")
    ax.set_title("(A) Template Rank Stability")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def _panel_placement(ax: plt.Axes, ablations: pd.DataFrame) -> None:
    rows = ablations[
        (ablations["ablation_name"] == "placement_robustness")
        & (ablations["metric"].isin(["range_ris", "range_flip"]))
        & (ablations["operator_name"].isin(["O4", "O5"]))
    ].copy()
    if rows.empty:
        ax.text(0.5, 0.5, "Placement robustness rows unavailable", ha="center", va="center")
        ax.set_axis_off()
        return
    pivot = (
        rows.pivot_table(
            index=["model_id", "task_id", "operator_name"],
            columns="metric",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=["range_ris", "range_flip"])
    )
    if pivot.empty:
        ax.text(0.5, 0.5, "Placement range values unavailable", ha="center", va="center")
        ax.set_axis_off()
        return
    colors = {"O4": "#d62728", "O5": "#9467bd"}
    for op, chunk in pivot.groupby("operator_name"):
        ax.scatter(
            chunk["range_ris"].astype(float),
            chunk["range_flip"].astype(float),
            label=str(op),
            s=55,
            color=colors.get(str(op), "#333333"),
            alpha=0.9,
        )
    ax.axvline(0.01, color="#444444", linestyle="--", linewidth=1.0)
    ax.axhline(0.01, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xlabel("range(RIS) across seed offsets")
    ax.set_ylabel("range(Flip) across seed offsets")
    ax.set_title("(B) Placement Robustness (thresholds at 0.01)")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def _panel_length(ax: plt.Axes, per_example: pd.DataFrame) -> None:
    focus = per_example[
        (per_example["template_id"] == "A")
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
    ].copy()
    if focus.empty:
        ax.text(0.5, 0.5, "No CORE_OPS rows for length panel", ha="center", va="center")
        ax.set_axis_off()
        return
    focus["delta_acc_pp_example"] = 100.0 * (
        focus["correct"].astype(float) - focus["clean_correct"].astype(float)
    )
    try:
        focus["len_quartile"] = pd.qcut(
            focus["orig_prompt_len_tokens"].astype(float),
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
            duplicates="drop",
        )
    except ValueError:
        ax.text(0.5, 0.5, "Length quartiles unavailable", ha="center", va="center")
        ax.set_axis_off()
        return
    grid = (
        focus.groupby(["len_quartile", "operator_family"], observed=True)["delta_acc_pp_example"]
        .mean()
        .reset_index()
        .pivot(index="len_quartile", columns="operator_family", values="delta_acc_pp_example")
    )
    if grid.empty:
        ax.text(0.5, 0.5, "Length quartile aggregation empty", ha="center", va="center")
        ax.set_axis_off()
        return
    mat = grid.to_numpy(dtype=float)
    vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
    vmax = 1.0 if vmax <= 0.0 else vmax
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            if np.isnan(mat[r, c]):
                continue
            ax.text(c, r, f"{mat[r, c]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(np.arange(len(grid.columns)), labels=[str(v) for v in grid.columns], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(grid.index)), labels=[str(v) for v in grid.index])
    ax.set_title("(C) Length Quartiles (mean ΔAcc pp / example)")
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    cbar.ax.tick_params(labelsize=8)


def _panel_scoring(ax: plt.Axes, ablations: pd.DataFrame) -> None:
    rows = ablations[
        (ablations["ablation_name"] == "scoring_swap")
        | (ablations["metric"].astype(str).str.contains("scoring", case=False, na=False))
    ].copy()
    if rows.empty:
        ax.text(
            0.5,
            0.5,
            "(D) Scoring swap ablation\nnot available in current artifacts",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_axis_off()
        return
    rows = rows.sort_values(["model_id", "task_id", "metric"])
    rows["label"] = rows["task_id"].astype(str)
    x = np.arange(len(rows))
    y = pd.to_numeric(rows["value"], errors="coerce").fillna(0.0).to_numpy()
    ax.bar(x, y, color="#17becf")
    ax.set_xticks(x, rows["label"], rotation=25, ha="right")
    ax.set_title("(D) Scoring swap")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
