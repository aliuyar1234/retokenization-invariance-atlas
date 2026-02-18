"""Bootstrap CI utilities (B=2000 stratified by gold label)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ria.integrity.hashes import GLOBAL_SEED, stable_hash32


@dataclass(frozen=True)
class BootstrapConfig:
    """Configuration for stratified bootstrap sampling."""

    b: int = 2000
    seed: int = GLOBAL_SEED


def compute_cell_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Compute core aggregate metrics for one grouped cell."""
    if frame.empty:
        return {
            "acc_clean": float("nan"),
            "acc_pert": float("nan"),
            "delta_acc_pp": float("nan"),
            "ris": float("nan"),
            "flip_rate": float("nan"),
        }

    acc_pert = float(frame["correct"].mean())
    acc_clean = float(frame["correct_clean"].mean())
    delta_acc_pp = 100.0 * (acc_pert - acc_clean)
    ris = acc_pert / max(acc_clean, 1e-6)
    flip_rate = float(frame["flip"].mean())
    return {
        "acc_clean": acc_clean,
        "acc_pert": acc_pert,
        "delta_acc_pp": delta_acc_pp,
        "ris": ris,
        "flip_rate": flip_rate,
    }


def stratified_bootstrap_samples(
    frame: pd.DataFrame,
    config: BootstrapConfig,
    group_key: str,
) -> dict[str, np.ndarray]:
    """Generate bootstrap metric samples for one cell."""
    if frame.empty:
        return {metric: np.array([], dtype=float) for metric in _METRIC_NAMES}

    stratum_indices = [
        group.index.to_numpy(dtype=int)
        for _, group in frame.groupby("gold_label", sort=True)
    ]
    rng = np.random.default_rng(config.seed ^ stable_hash32(group_key))

    samples = {metric: np.zeros(config.b, dtype=float) for metric in _METRIC_NAMES}
    for i in range(config.b):
        sampled_idx_parts = [
            rng.choice(idxs, size=len(idxs), replace=True) for idxs in stratum_indices
        ]
        sampled_idx = np.concatenate(sampled_idx_parts, axis=0)
        sampled = frame.loc[sampled_idx]
        metrics = compute_cell_metrics(sampled)
        for metric in _METRIC_NAMES:
            samples[metric][i] = float(metrics[metric])
    return samples


def summarize_bootstrap(
    per_example: pd.DataFrame,
    group_cols: Sequence[str],
    config: BootstrapConfig = BootstrapConfig(),
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute bootstrap CIs by group and return (summary_df, npz_payload)."""
    rows: list[dict[str, float | str]] = []
    payload: dict[str, np.ndarray] = {}

    ordered = per_example.sort_values(list(group_cols)).reset_index(drop=True)
    for group_values, group in ordered.groupby(list(group_cols), sort=True):
        values_tuple = group_values if isinstance(group_values, tuple) else (group_values,)
        group_key_parts = [f"{col}={val}" for col, val in zip(group_cols, values_tuple)]
        group_key = "|".join(group_key_parts)

        samples = stratified_bootstrap_samples(group, config=config, group_key=group_key)
        point = compute_cell_metrics(group)

        row: dict[str, float | str] = {}
        for col, val in zip(group_cols, values_tuple):
            row[str(col)] = str(val)
        row["n_examples"] = int(len(group))

        for metric in _METRIC_NAMES:
            arr = samples[metric]
            if arr.size == 0:
                ci_low = float("nan")
                ci_high = float("nan")
                p_two = float("nan")
            else:
                ci_low = float(np.percentile(arr, 2.5))
                ci_high = float(np.percentile(arr, 97.5))
                p_two = _two_sided_bootstrap_p(arr)

            row[metric] = float(point[metric])
            row[f"{metric}_ci_low"] = ci_low
            row[f"{metric}_ci_high"] = ci_high
            row[f"{metric}_bootstrap_p_two_sided"] = p_two
            payload[f"{group_key}|{metric}"] = arr
        rows.append(row)

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(list(group_cols)).reset_index(drop=True)

    payload["metric_names"] = np.array(_METRIC_NAMES, dtype=object)
    payload["group_cols"] = np.array(list(group_cols), dtype=object)
    return summary, payload


def _two_sided_bootstrap_p(samples: np.ndarray) -> float:
    if samples.size == 0:
        return float("nan")
    ge_zero = float(np.mean(samples >= 0.0))
    le_zero = float(np.mean(samples <= 0.0))
    return min(1.0, 2.0 * min(ge_zero, le_zero))


_METRIC_NAMES = ("acc_clean", "acc_pert", "delta_acc_pp", "ris", "flip_rate")
