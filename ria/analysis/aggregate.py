"""JSONL to table aggregation utilities for RIA Phase 05."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ria.ops.registry import OPERATOR_FAMILIES


def load_runs_dataframe(run_paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read run JSONL files into one normalized DataFrame."""
    rows: list[dict[str, Any]] = []
    for raw_path in run_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                text = raw.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                row["_source_path"] = str(path)
                rows.append(row)

    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    _normalize_run_frame_types(frame)
    return frame


def build_per_example_table(run_frame: pd.DataFrame) -> pd.DataFrame:
    """Build per-example table with clean baselines and derived metrics."""
    if run_frame.empty:
        return run_frame.copy()

    key_cols = [
        "run_id",
        "model_id",
        "task_id",
        "example_id",
        "template_id",
        "canon_policy",
        "placement_seed_offset",
    ]
    clean_cols = key_cols + ["pred_label", "margin", "correct", "top1_score", "top2_score"]
    clean_rows = run_frame[run_frame["operator_name"] == "CLEAN"][clean_cols].rename(
        columns={
            "pred_label": "clean_pred_label",
            "margin": "clean_margin",
            "correct": "clean_correct",
            "top1_score": "clean_top1_score",
            "top2_score": "clean_top2_score",
        }
    )

    merged = run_frame.merge(clean_rows, on=key_cols, how="left", validate="many_to_one")
    merged = merged[~merged["clean_pred_label"].isna()].copy()
    merged["correct_clean"] = merged["clean_correct"]
    merged["flip"] = (merged["pred_label"] != merged["clean_pred_label"]).astype(int)
    merged["abs_delta_margin"] = (merged["margin"] - merged["clean_margin"]).abs()
    merged["operator_family"] = merged["operator_name"].map(_OPERATOR_TO_FAMILY).fillna("clean")
    merged["is_clean"] = (merged["operator_name"] == "CLEAN")
    return merged.reset_index(drop=True)


def aggregate_main_results(per_example: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-example rows to analysis cells."""
    if per_example.empty:
        return pd.DataFrame()

    group_cols = [
        "model_id",
        "task_id",
        "template_id",
        "canon_policy",
        "operator_name",
        "operator_family",
    ]
    rows: list[dict[str, Any]] = []
    for group_values, group in per_example.groupby(group_cols, sort=True):
        values_tuple = group_values if isinstance(group_values, tuple) else (group_values,)
        row = {name: value for name, value in zip(group_cols, values_tuple)}
        row["n_examples"] = int(len(group))
        row["acc_pert"] = float(group["correct"].mean())
        row["acc_clean"] = float(group["clean_correct"].mean())
        row["delta_acc_pp"] = 100.0 * (row["acc_pert"] - row["acc_clean"])
        row["ris"] = float(row["acc_pert"] / max(row["acc_clean"], 1e-6))
        row["flip_rate"] = float(group["flip"].mean())
        row["td_lcs_scope"] = float(group["td_lcs_scope"].mean())
        row["td_edit_scope"] = float(group["td_edit_scope"].mean())
        row["char_edit_rate_scope"] = float(group["char_edit_rate_scope"].mean())
        row["margin"] = float(group["margin"].mean())
        row["clean_margin"] = float(group["clean_margin"].mean())
        row["abs_delta_margin"] = float(group["abs_delta_margin"].mean())
        row["spearman_td_lcs_vs_flip"] = spearman_rho(group["td_lcs_scope"], group["flip"])
        row["spearman_td_edit_vs_flip"] = spearman_rho(group["td_edit_scope"], group["flip"])
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(group_cols).reset_index(drop=True)
    return out


def write_per_example_parquet(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write per-example table parquet."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return output


def write_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write DataFrame to CSV with stable ordering."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output


def spearman_rho(x: Iterable[float], y: Iterable[float]) -> float:
    """Spearman rho using average ranks for ties."""
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    if x_arr.size == 0 or y_arr.size == 0 or x_arr.size != y_arr.size:
        return float("nan")
    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return 0.0
    rho = np.corrcoef(rx, ry)[0, 1]
    return float(rho)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _normalize_run_frame_types(frame: pd.DataFrame) -> None:
    for col in [
        "margin",
        "top1_score",
        "top2_score",
        "td_lcs_scope",
        "td_edit_scope",
        "char_edit_rate_scope",
    ]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    for col in ["correct", "was_truncated", "semantics_violation", "operator_applied"]:
        if col in frame.columns:
            frame[col] = frame[col].map(_coerce_bool)

    if "placement_seed_offset" in frame.columns:
        frame["placement_seed_offset"] = pd.to_numeric(
            frame["placement_seed_offset"], errors="coerce"
        ).fillna(0).astype(int)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return False


_OPERATOR_TO_FAMILY = {
    operator: family
    for family, operators in OPERATOR_FAMILIES.items()
    for operator in operators
}
