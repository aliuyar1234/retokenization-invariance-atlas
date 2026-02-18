"""Fig3: RIS/DeltaAcc atlas with recoverability overlay."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.ops.registry import CORE_OPS
from ria.viz.common import add_footer, require_columns, save_figure

REQUIRED_MAIN = [
    "model_id",
    "task_id",
    "template_id",
    "canon_policy",
    "operator_name",
    "delta_acc_pp",
    "ris",
]
REQUIRED_MITIGATION = [
    "model_id",
    "task_id",
    "operator_name",
    "recoverability_full_clipped",
]
REQUIRED_G8 = [
    "model_id",
    "task_id",
    "full_point_pp",
    "full_low_pp",
    "min_point_pp",
    "min_low_pp",
]


def render(
    main_results: pd.DataFrame,
    mitigation: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
    model_order: list[str],
    task_order: list[str],
    g8_per_setting: pd.DataFrame | None = None,
) -> None:
    """Render Figure 3 to PDF and PNG."""
    require_columns(main_results, REQUIRED_MAIN, label="main_results.csv")
    require_columns(mitigation, REQUIRED_MITIGATION, label="mitigation.csv")
    if g8_per_setting is not None:
        require_columns(g8_per_setting, REQUIRED_G8, label="g8_per_setting.csv")

    focus = main_results[
        (main_results["template_id"] == "A")
        & (main_results["canon_policy"] == "none")
        & (main_results["operator_name"].isin(CORE_OPS))
    ].copy()
    if focus.empty:
        raise ValueError("Fig3 requires CORE_OPS rows in main_results.csv for template A / canon_policy=none.")

    mitig = mitigation[mitigation["operator_name"].isin(CORE_OPS)].copy()
    vmax = float(np.nanmax(np.abs(focus["delta_acc_pp"].to_numpy(dtype=float))))
    vmax = 1.0 if not np.isfinite(vmax) or vmax <= 0.0 else vmax

    n_models = max(1, len(model_order))
    fig, axes = plt.subplots(1, n_models, figsize=(6.9 * n_models, 6.0), squeeze=False)
    axes_row = axes[0]
    image = None
    for i, model_id in enumerate(model_order):
        ax = axes_row[i]
        delta_matrix = np.full((len(CORE_OPS), len(task_order)), np.nan, dtype=float)
        ris_matrix = np.full((len(CORE_OPS), len(task_order)), np.nan, dtype=float)
        rec_matrix = np.full((len(CORE_OPS), len(task_order)), np.nan, dtype=float)
        for r, op in enumerate(CORE_OPS):
            for c, task in enumerate(task_order):
                row = focus[
                    (focus["model_id"] == model_id)
                    & (focus["task_id"] == task)
                    & (focus["operator_name"] == op)
                ]
                if not row.empty:
                    delta_matrix[r, c] = float(row.iloc[0]["delta_acc_pp"])
                    ris_matrix[r, c] = float(row.iloc[0]["ris"])
                mrow = mitig[
                    (mitig["model_id"] == model_id)
                    & (mitig["task_id"] == task)
                    & (mitig["operator_name"] == op)
                ]
                if not mrow.empty:
                    rec_matrix[r, c] = float(mrow.iloc[0]["recoverability_full_clipped"])

        image = ax.imshow(delta_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for r in range(len(CORE_OPS)):
            for c in range(len(task_order)):
                if np.isnan(delta_matrix[r, c]):
                    continue
                label = f"{delta_matrix[r, c]:+.1f}pp\nRIS {ris_matrix[r, c]:.3f}"
                ax.text(c, r, label, ha="center", va="center", fontsize=9, color="#111111")
                if not np.isnan(rec_matrix[r, c]):
                    size = 18.0 + 70.0 * float(np.clip(rec_matrix[r, c], 0.0, 1.0))
                    ax.scatter(
                        [c],
                        [r],
                        s=size,
                        facecolors="none",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=4,
                    )
        task_labels = [_task_short(task) for task in task_order]
        ax.set_xticks(np.arange(len(task_labels)), labels=task_labels, rotation=15, ha="right")
        ax.set_yticks(np.arange(len(CORE_OPS)), labels=CORE_OPS)
        ax.set_title(_compact_model(model_id))
        ax.set_xlabel("Task")
        if i == 0:
            ax.set_ylabel("Operator")
        ax.tick_params(labelsize=10)

    if image is not None:
        cbar = fig.colorbar(image, ax=axes_row.tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("ΔAcc (pp), perturbed vs clean")

    callout = _build_no_harm_callout(g8_per_setting)
    fig.text(0.01, 0.985, callout, fontsize=6.5, ha="left", va="top", color="#222222")
    fig.suptitle(
        "Fig3: RIS Atlas (color=ΔAcc, text=RIS) + Recoverability overlay (circle size)",
        fontsize=11,
    )
    fig.text(0.5, 0.02, "Scope-only operators (question/passage only), gated rows only", ha="center", fontsize=7.5)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _build_no_harm_callout(g8_per_setting: pd.DataFrame | None) -> str:
    if g8_per_setting is None or g8_per_setting.empty:
        return "No-harm callout: g8_per_setting.csv unavailable."
    selected_policy = "full" if bool((g8_per_setting["full_low_pp"] >= -0.3).all()) else "min"
    low_col = "full_low_pp" if selected_policy == "full" else "min_low_pp"
    point_col = "full_point_pp" if selected_policy == "full" else "min_point_pp"
    min_low = float(g8_per_setting[low_col].min())
    parts = [
        f"{row.model_id.split('/')[-1]}:{row.task_id} {float(getattr(row, point_col)):+.3f}pp"
        for row in g8_per_setting.itertuples()
    ]
    joined = "; ".join(parts)
    return (
        f"No-harm ({selected_policy}) callout | min CI low: {min_low:+.3f}pp | "
        f"per-setting ΔAcc(clean->canon(clean)): {joined}"
    )


def _compact_model(model_id: str) -> str:
    if "gemma" in model_id.lower():
        return "Gemma-2-2B"
    if "llama" in model_id.lower():
        return "Llama-3-8B"
    return model_id


def _task_short(task_id: str) -> str:
    tid = str(task_id).lower()
    if tid == "arc_challenge":
        return "ARC-C"
    if tid == "mmlu_subset":
        return "MMLU-8"
    if tid == "boolq":
        return "BoolQ"
    return str(task_id)
