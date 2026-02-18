"""Fig6: Qualitative failure-repair gallery from logged rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ria.ops.registry import CORE_OPS
from ria.viz.common import add_footer, require_columns, save_figure

REQUIRED_COLUMNS = [
    "model_id",
    "task_id",
    "example_id",
    "template_id",
    "canon_policy",
    "operator_name",
    "correct",
    "correct_clean",
    "clean_pred_label",
    "clean_margin",
    "pred_label",
    "margin",
    "gold_label",
    "td_lcs_scope",
    "char_edit_rate_scope",
    "event_count",
    "options_block_sha256",
    "answer_marker_sha256",
    "prompt_sha256",
]


def render(
    per_example: pd.DataFrame,
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
    task_order: list[str],
) -> None:
    """Render Figure 6 to PDF and PNG."""
    require_columns(per_example, REQUIRED_COLUMNS, label="per_example.parquet")
    cases = _select_cases(per_example, task_order=task_order)
    if not cases:
        raise ValueError("Fig6 requires at least one case with clean correct / pert wrong / canon repaired.")

    n_rows = max(1, len(task_order))
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.2, 3.8 * n_rows), squeeze=False)
    axis_idx = 0
    for task in task_order:
        task_cases = [case for case in cases if case["task_id"] == task][:2]
        for local_idx in range(2):
            row_idx = axis_idx // n_cols
            col_idx = axis_idx % n_cols
            ax = axes[row_idx][col_idx]
            axis_idx += 1
            if local_idx >= len(task_cases):
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"{task}: no qualifying case", ha="center", va="center")
                continue
            case = task_cases[local_idx]
            _draw_case(ax, case, index_label=f"{task} case {local_idx + 1}")

    fig.suptitle(
        "Fig6: Qualitative failure + repair gallery (deterministic case selection)",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.04,
        "Prompt text is not logged in current schema; panel uses deterministic hash + score evidence.",
        ha="center",
        fontsize=9,
        color="#333333",
    )
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _select_cases(per_example: pd.DataFrame, *, task_order: list[str]) -> list[dict[str, Any]]:
    focus = per_example[
        (per_example["template_id"] == "A")
        & (per_example["operator_name"].isin(CORE_OPS))
    ].copy()
    none_rows = focus[focus["canon_policy"] == "none"].copy()
    canon_rows = focus[focus["canon_policy"].isin(["full", "min"])].copy()

    clean_rows = per_example[
        (per_example["template_id"] == "A")
        & (per_example["operator_name"] == "CLEAN")
        & (per_example["canon_policy"] == "none")
    ][
        [
            "model_id",
            "task_id",
            "example_id",
            "template_id",
            "placement_seed_offset",
            "prompt_sha256",
            "pred_label",
            "margin",
        ]
    ].rename(
        columns={
            "prompt_sha256": "clean_prompt_sha256",
            "pred_label": "clean_row_pred_label",
            "margin": "clean_row_margin",
        }
    )

    failing = none_rows[
        (none_rows["correct_clean"].astype(bool))
        & (~none_rows["correct"].astype(bool))
    ].copy()
    failing = failing.sort_values(["task_id", "example_id", "model_id", "operator_name"])

    results: list[dict[str, Any]] = []
    for task_id in task_order:
        picked = 0
        chunk = failing[failing["task_id"] == task_id]
        for row in chunk.itertuples():
            selector = (
                (canon_rows["model_id"] == row.model_id)
                & (canon_rows["task_id"] == row.task_id)
                & (canon_rows["example_id"] == row.example_id)
                & (canon_rows["template_id"] == row.template_id)
                & (canon_rows["operator_name"] == row.operator_name)
                & (canon_rows["placement_seed_offset"] == row.placement_seed_offset)
            )
            candidates = canon_rows[selector & (canon_rows["correct"].astype(bool))]
            if candidates.empty:
                continue
            preferred = candidates[candidates["canon_policy"] == "full"]
            canon = preferred.iloc[0] if not preferred.empty else candidates.iloc[0]
            clean_match = clean_rows[
                (clean_rows["model_id"] == row.model_id)
                & (clean_rows["task_id"] == row.task_id)
                & (clean_rows["example_id"] == row.example_id)
                & (clean_rows["template_id"] == row.template_id)
                & (clean_rows["placement_seed_offset"] == row.placement_seed_offset)
            ]
            clean_prompt_sha = clean_match.iloc[0]["clean_prompt_sha256"] if not clean_match.empty else ""
            clean_row_pred = clean_match.iloc[0]["clean_row_pred_label"] if not clean_match.empty else ""
            clean_row_margin = clean_match.iloc[0]["clean_row_margin"] if not clean_match.empty else np.nan
            results.append(
                {
                    "task_id": str(row.task_id),
                    "model_id": str(row.model_id),
                    "example_id": str(row.example_id),
                    "operator_name": str(row.operator_name),
                    "canon_policy": str(canon["canon_policy"]),
                    "gold_label": str(row.gold_label),
                    "clean_pred": str(row.clean_pred_label),
                    "clean_margin": float(row.clean_margin),
                    "clean_row_pred": str(clean_row_pred),
                    "clean_row_margin": float(clean_row_margin) if np.isfinite(clean_row_margin) else np.nan,
                    "pert_pred": str(row.pred_label),
                    "pert_margin": float(row.margin),
                    "canon_pred": str(canon["pred_label"]),
                    "canon_margin": float(canon["margin"]),
                    "td_lcs_scope": float(row.td_lcs_scope),
                    "char_edit_rate_scope": float(row.char_edit_rate_scope),
                    "event_count": int(row.event_count),
                    "options_block_sha256": str(row.options_block_sha256),
                    "answer_marker_sha256": str(row.answer_marker_sha256),
                    "clean_prompt_sha256": str(clean_prompt_sha),
                    "pert_prompt_sha256": str(row.prompt_sha256),
                    "canon_prompt_sha256": str(canon["prompt_sha256"]),
                }
            )
            picked += 1
            if picked >= 2:
                break
    return results


def _draw_case(ax: plt.Axes, case: dict[str, Any], *, index_label: str) -> None:
    ax.set_axis_off()
    text = [
        f"{index_label}",
        f"Model: {case['model_id']}",
        f"Example: {case['example_id']} | Op: {case['operator_name']} | Canon: {case['canon_policy']}",
        f"Gold: {case['gold_label']}",
        f"Clean  pred={case['clean_pred']} margin={case['clean_margin']:+.3f}",
        f"Pert   pred={case['pert_pred']} margin={case['pert_margin']:+.3f}",
        f"Canon  pred={case['canon_pred']} margin={case['canon_margin']:+.3f}",
        f"TD={case['td_lcs_scope']:.3f} | char_edit={case['char_edit_rate_scope']:.3f} | events={case['event_count']}",
        f"options_hash={case['options_block_sha256'][:12]}... answer_hash={case['answer_marker_sha256'][:12]}...",
        f"prompt_sha clean={case['clean_prompt_sha256'][:12]}... "
        f"pert={case['pert_prompt_sha256'][:12]}... canon={case['canon_prompt_sha256'][:12]}...",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(text),
        ha="left",
        va="top",
        fontsize=9,
        family="monospace",
    )
