"""Build per-example and aggregate tables with bootstrap CIs."""

from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ria.analysis.aggregate import (
    aggregate_main_results,
    build_per_example_table,
    load_runs_dataframe,
    spearman_rho,
    write_csv,
    write_per_example_parquet,
)
from ria.analysis.bootstrap import BootstrapConfig, summarize_bootstrap
from ria.analysis.plan_enforce import AnalysisPlan, enforce_primary_output, load_analysis_plan
from ria.integrity.hashes import stable_hash32
from ria.ops.registry import CORE_OPS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-paths",
        default=(
            "outputs/runs/google/gemma-2-2b-it/main.jsonl,"
            "outputs/runs/meta-llama/Meta-Llama-3-8B-Instruct/main.jsonl"
        ),
        help="Comma-separated explicit run JSONL paths. Preferred over --run-glob when provided.",
    )
    parser.add_argument(
        "--run-glob",
        default="outputs/runs/**/main.jsonl",
        help="Glob for run JSONL files (recursive).",
    )
    parser.add_argument(
        "--analysis-plan",
        default="plans/analysis_plan.yaml",
        help="Path to analysis plan YAML.",
    )
    parser.add_argument(
        "--ablations-root",
        default="outputs/runs/ablations",
        help="Directory containing ablation JSONL files.",
    )
    parser.add_argument("--tables-dir", default="outputs/tables", help="Tables output directory.")
    parser.add_argument("--stats-dir", default="outputs/stats", help="Stats output directory.")
    parser.add_argument("--bootstrap-b", type=int, default=2000, help="Bootstrap resamples.")
    parser.add_argument("--bootstrap-seed", type=int, default=20260217, help="Bootstrap seed.")
    parser.add_argument(
        "--primary-template-id",
        default="A",
        choices=["A", "B"],
        help="Template id used for primary main_results export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    explicit_paths = [Path(part.strip()) for part in str(args.run_paths).split(",") if part.strip()]
    run_paths = [path for path in explicit_paths if path.exists()]
    if not run_paths:
        run_paths = sorted(Path(path) for path in glob(args.run_glob, recursive=True))
    if not run_paths:
        raise FileNotFoundError(
            f"No run files found. Checked --run-paths={args.run_paths!r} and --run-glob={args.run_glob!r}"
        )

    tables_dir = Path(args.tables_dir)
    stats_dir = Path(args.stats_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    run_frame = load_runs_dataframe(run_paths)
    if run_frame.empty:
        raise ValueError("No rows were loaded from run JSONL files.")

    per_example = build_per_example_table(run_frame)
    write_per_example_parquet(per_example, tables_dir / "per_example.parquet")

    all_aggregates = aggregate_main_results(per_example)
    plan = load_analysis_plan(args.analysis_plan)
    primary_main = _build_primary_main_results(
        all_aggregates=all_aggregates,
        per_example=per_example,
        plan=plan,
        template_id=args.primary_template_id,
        bootstrap_b=args.bootstrap_b,
        bootstrap_seed=args.bootstrap_seed,
    )
    enforce_primary_output(
        plan,
        models=set(primary_main["model_id"].unique()),
        tasks=set(primary_main["task_id"].unique()),
        operators=set(primary_main["operator_name"].unique()),
        metrics={
            "acc_clean",
            "acc_pert",
            "delta_acc_pp",
            "ris",
            "flip_rate",
            "td_lcs_scope",
            "spearman_td_lcs_vs_flip",
        },
        output_name="outputs/tables/main_results.csv",
    )
    write_csv(primary_main, tables_dir / "main_results.csv")

    mitigation = _build_mitigation_table(all_aggregates, template_id=args.primary_template_id)
    write_csv(mitigation, tables_dir / "mitigation.csv")

    ablations = _build_ablations_table(
        main_run_frame=run_frame,
        ablations_root=Path(args.ablations_root),
        models=sorted(plan.primary_models),
        tasks=sorted(plan.primary_tasks),
    )
    write_csv(ablations, tables_dir / "ablations.csv")

    bootstrap_payload = _bootstrap_payload_for_export(
        per_example=per_example,
        template_id=args.primary_template_id,
        bootstrap_b=args.bootstrap_b,
        bootstrap_seed=args.bootstrap_seed,
    )
    np.savez_compressed(stats_dir / "bootstrap.npz", **bootstrap_payload)

    print(f"[make_tables] run_files={len(run_paths)}")
    print(f"[make_tables] wrote {tables_dir / 'per_example.parquet'}")
    print(f"[make_tables] wrote {tables_dir / 'main_results.csv'}")
    print(f"[make_tables] wrote {tables_dir / 'mitigation.csv'}")
    print(f"[make_tables] wrote {tables_dir / 'ablations.csv'}")
    print(f"[make_tables] wrote {stats_dir / 'bootstrap.npz'}")


def _build_primary_main_results(
    *,
    all_aggregates: pd.DataFrame,
    per_example: pd.DataFrame,
    plan: AnalysisPlan,
    template_id: str,
    bootstrap_b: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    primary = all_aggregates[
        (all_aggregates["template_id"] == template_id)
        & (all_aggregates["canon_policy"] == "none")
        & (all_aggregates["operator_name"].isin(CORE_OPS))
        & (all_aggregates["model_id"].isin(plan.primary_models))
        & (all_aggregates["task_id"].isin(plan.primary_tasks))
        & (all_aggregates["operator_name"].isin(plan.primary_operators_core))
    ].copy()
    if primary.empty:
        raise ValueError("Primary main_results would be empty; verify run inputs and filters.")

    group_cols = [
        "model_id",
        "task_id",
        "template_id",
        "canon_policy",
        "operator_name",
        "operator_family",
    ]
    boot_input = per_example[
        (per_example["template_id"] == template_id)
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
        & (per_example["model_id"].isin(plan.primary_models))
        & (per_example["task_id"].isin(plan.primary_tasks))
        & (per_example["operator_name"].isin(plan.primary_operators_core))
    ].copy()
    boot_summary, _payload = summarize_bootstrap(
        boot_input,
        group_cols=group_cols,
        config=BootstrapConfig(b=bootstrap_b, seed=bootstrap_seed),
    )
    ci_cols = [
        col
        for col in boot_summary.columns
        if col.endswith("_ci_low")
        or col.endswith("_ci_high")
        or col.endswith("_bootstrap_p_two_sided")
    ]
    main = primary.merge(
        boot_summary[group_cols + ci_cols],
        on=group_cols,
        how="left",
    )
    return main.sort_values(group_cols).reset_index(drop=True)


def _bootstrap_payload_for_export(
    *,
    per_example: pd.DataFrame,
    template_id: str,
    bootstrap_b: int,
    bootstrap_seed: int,
) -> dict[str, np.ndarray]:
    boot_input = per_example[
        (per_example["template_id"] == template_id)
        & (per_example["canon_policy"] == "none")
        & (per_example["operator_name"].isin(CORE_OPS))
    ].copy()
    group_cols = [
        "model_id",
        "task_id",
        "template_id",
        "canon_policy",
        "operator_name",
        "operator_family",
    ]
    _summary, payload = summarize_bootstrap(
        boot_input,
        group_cols=group_cols,
        config=BootstrapConfig(b=bootstrap_b, seed=bootstrap_seed),
    )
    payload["template_id"] = np.array([template_id], dtype=object)
    payload["bootstrap_b"] = np.array([bootstrap_b], dtype=np.int64)
    payload["bootstrap_seed"] = np.array([bootstrap_seed], dtype=np.int64)
    return payload


def _build_mitigation_table(all_aggregates: pd.DataFrame, template_id: str) -> pd.DataFrame:
    focus = all_aggregates[all_aggregates["template_id"] == template_id].copy()
    if focus.empty:
        return pd.DataFrame(
            columns=[
                "model_id",
                "task_id",
                "template_id",
                "operator_name",
                "operator_family",
                "acc_clean",
                "acc_pert",
                "acc_canon_full",
                "acc_canon_min",
                "recoverability_full",
                "recoverability_full_clipped",
                "recoverability_min",
                "recoverability_min_clipped",
                "td_reduction_full",
                "td_reduction_min",
                "no_harm_delta_acc_full",
                "no_harm_delta_acc_min",
            ]
        )

    rows: list[dict[str, Any]] = []
    for (model_id, task_id), chunk in focus.groupby(["model_id", "task_id"], sort=True):
        clean_none = _lookup_row(chunk, operator_name="CLEAN", canon_policy="none")
        clean_full = _lookup_row(chunk, operator_name="CLEAN", canon_policy="full")
        clean_min = _lookup_row(chunk, operator_name="CLEAN", canon_policy="min")
        if clean_none is None:
            continue

        no_harm_full = _safe_delta(clean_full, clean_none)
        no_harm_min = _safe_delta(clean_min, clean_none)

        for operator_name in CORE_OPS:
            pert_none = _lookup_row(chunk, operator_name=operator_name, canon_policy="none")
            if pert_none is None:
                continue
            pert_full = _lookup_row(chunk, operator_name=operator_name, canon_policy="full")
            pert_min = _lookup_row(chunk, operator_name=operator_name, canon_policy="min")

            acc_clean = float(clean_none["acc_pert"])
            acc_pert = float(pert_none["acc_pert"])
            acc_full = float(pert_full["acc_pert"]) if pert_full is not None else float("nan")
            acc_min = float(pert_min["acc_pert"]) if pert_min is not None else float("nan")

            rec_full = _recoverability(acc_clean=acc_clean, acc_pert=acc_pert, acc_canon=acc_full)
            rec_min = _recoverability(acc_clean=acc_clean, acc_pert=acc_pert, acc_canon=acc_min)

            td_reduction_full = (
                float(pert_none["td_lcs_scope"]) - float(pert_full["td_lcs_scope"])
                if pert_full is not None
                else float("nan")
            )
            td_reduction_min = (
                float(pert_none["td_lcs_scope"]) - float(pert_min["td_lcs_scope"])
                if pert_min is not None
                else float("nan")
            )

            rows.append(
                {
                    "model_id": model_id,
                    "task_id": task_id,
                    "template_id": template_id,
                    "operator_name": operator_name,
                    "operator_family": str(pert_none["operator_family"]),
                    "acc_clean": acc_clean,
                    "acc_pert": acc_pert,
                    "acc_canon_full": acc_full,
                    "acc_canon_min": acc_min,
                    "recoverability_full": rec_full,
                    "recoverability_full_clipped": _clip01(rec_full),
                    "recoverability_min": rec_min,
                    "recoverability_min_clipped": _clip01(rec_min),
                    "td_reduction_full": td_reduction_full,
                    "td_reduction_min": td_reduction_min,
                    "no_harm_delta_acc_full": no_harm_full,
                    "no_harm_delta_acc_min": no_harm_min,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["model_id", "task_id", "operator_name"]).reset_index(drop=True)
    return out


def _lookup_row(frame: pd.DataFrame, operator_name: str, canon_policy: str) -> pd.Series | None:
    rows = frame[
        (frame["operator_name"] == operator_name)
        & (frame["canon_policy"] == canon_policy)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def _safe_delta(row_a: pd.Series | None, row_b: pd.Series | None) -> float:
    if row_a is None or row_b is None:
        return float("nan")
    return float(row_a["acc_pert"]) - float(row_b["acc_pert"])


def _recoverability(acc_clean: float, acc_pert: float, acc_canon: float) -> float:
    if np.isnan(acc_canon):
        return float("nan")
    return float((acc_canon - acc_pert) / (acc_clean - acc_pert + 1e-6))


def _clip01(value: float) -> float:
    if np.isnan(value):
        return value
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _build_ablations_table(
    *,
    main_run_frame: pd.DataFrame,
    ablations_root: Path,
    models: list[str],
    tasks: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    template_path = ablations_root / "template_dependence.jsonl"
    placement_path = ablations_root / "placement_robustness.jsonl"
    canon_path = ablations_root / "canon_compare.jsonl"

    if template_path.exists():
        frame = load_runs_dataframe([template_path])
        for model_id in models:
            for task_id in tasks:
                da = _template_deltas_from_frame(frame, model_id=model_id, task_id=task_id, template_id="A")
                db = _template_deltas_from_frame(frame, model_id=model_id, task_id=task_id, template_id="B")
                if da is None or db is None:
                    continue
                ra = _ranks_from_deltas(da)
                rb = _ranks_from_deltas(db)
                rho = float(
                    spearman_rho(
                        [ra[op] for op in CORE_OPS],
                        [rb[op] for op in CORE_OPS],
                    )
                )
                rows.append(
                    {
                        "ablation_name": "template_dependence",
                        "model_id": model_id,
                        "task_id": task_id,
                        "operator_name": "",
                        "metric": "rank_spearman_rho_delta_acc_pp",
                        "value": rho,
                    }
                )
                for op in CORE_OPS:
                    rows.append(
                        {
                            "ablation_name": "template_dependence",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": op,
                            "metric": "delta_acc_pp_template_A",
                            "value": float(da[op]),
                        }
                    )
                    rows.append(
                        {
                            "ablation_name": "template_dependence",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": op,
                            "metric": "delta_acc_pp_template_B",
                            "value": float(db[op]),
                        }
                    )
                    rows.append(
                        {
                            "ablation_name": "template_dependence",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": op,
                            "metric": "rank_template_A",
                            "value": int(ra[op]),
                        }
                    )
                    rows.append(
                        {
                            "ablation_name": "template_dependence",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": op,
                            "metric": "rank_template_B",
                            "value": int(rb[op]),
                        }
                    )

    if placement_path.exists() and not main_run_frame.empty:
        frame = load_runs_dataframe([placement_path])
        frame = frame[
            (frame["template_id"] == "A")
            & (frame["canon_policy"] == "none")
            & (frame["operator_name"].isin(["O4", "O5"]))
            & (frame["placement_seed_offset"].isin([0, 1, 2, 3]))
        ].copy()
        clean = main_run_frame[
            (main_run_frame["template_id"] == "A")
            & (main_run_frame["canon_policy"] == "none")
            & (main_run_frame["operator_name"] == "CLEAN")
            & (main_run_frame["placement_seed_offset"] == 0)
        ].copy()
        clean_pred = {
            (str(r.model_id), str(r.task_id), str(r.example_id)): str(r.pred_label)
            for r in clean.itertuples()
        }
        for model_id in models:
            for task_id in tasks:
                for op in ["O4", "O5"]:
                    op_rows = frame[
                        (frame["model_id"] == model_id)
                        & (frame["task_id"] == task_id)
                        & (frame["operator_name"] == op)
                    ]
                    ris_by_seed: dict[int, float] = {}
                    flip_by_seed: dict[int, float] = {}
                    for seed in [0, 1, 2, 3]:
                        seed_rows = op_rows[op_rows["placement_seed_offset"] == seed]
                        if seed_rows.empty:
                            continue
                        eids = set(str(v) for v in seed_rows["example_id"])
                        clean_rows = clean[
                            (clean["model_id"] == model_id)
                            & (clean["task_id"] == task_id)
                            & (clean["example_id"].isin(eids))
                        ]
                        if clean_rows.empty:
                            continue
                        acc_clean = float(clean_rows["correct"].mean())
                        acc_pert = float(seed_rows["correct"].mean())
                        ris_by_seed[seed] = float(acc_pert / max(acc_clean, 1e-6))
                        flips: list[int] = []
                        for r in seed_rows.itertuples():
                            baseline = clean_pred.get((str(r.model_id), str(r.task_id), str(r.example_id)))
                            if baseline is None:
                                continue
                            flips.append(1 if str(r.pred_label) != baseline else 0)
                        if flips:
                            flip_by_seed[seed] = float(np.mean(flips))
                    if len(ris_by_seed) == 4 and len(flip_by_seed) == 4:
                        range_ris = float(max(ris_by_seed.values()) - min(ris_by_seed.values()))
                        range_flip = float(max(flip_by_seed.values()) - min(flip_by_seed.values()))
                        rows.append(
                            {
                                "ablation_name": "placement_robustness",
                                "model_id": model_id,
                                "task_id": task_id,
                                "operator_name": op,
                                "metric": "range_ris",
                                "value": range_ris,
                            }
                        )
                        rows.append(
                            {
                                "ablation_name": "placement_robustness",
                                "model_id": model_id,
                                "task_id": task_id,
                                "operator_name": op,
                                "metric": "range_flip",
                                "value": range_flip,
                            }
                        )
                    for seed, value in sorted(ris_by_seed.items()):
                        rows.append(
                            {
                                "ablation_name": "placement_robustness",
                                "model_id": model_id,
                                "task_id": task_id,
                                "operator_name": op,
                                "metric": f"ris_seed_{seed}",
                                "value": value,
                            }
                        )
                    for seed, value in sorted(flip_by_seed.items()):
                        rows.append(
                            {
                                "ablation_name": "placement_robustness",
                                "model_id": model_id,
                                "task_id": task_id,
                                "operator_name": op,
                                "metric": f"flip_seed_{seed}",
                                "value": value,
                            }
                        )

    if canon_path.exists():
        frame = load_runs_dataframe([canon_path])
        for model_id in models:
            for task_id in tasks:
                chunk = frame[
                    (frame["model_id"] == model_id)
                    & (frame["task_id"] == task_id)
                    & (frame["template_id"] == "A")
                    & (frame["operator_name"] == "CLEAN")
                    & (frame["placement_seed_offset"] == 0)
                    & (frame["canon_policy"].isin(["none", "min", "full"]))
                ]
                merged = _merge_canon_clean_rows(chunk)
                if merged is None:
                    continue
                full_point, full_low, full_high = _bootstrap_delta_pp_from_columns(
                    merged,
                    numer_col="correct_full",
                    denom_col="correct_none",
                    seed_key=f"{model_id}|{task_id}|canon_full_clean",
                )
                min_point, min_low, min_high = _bootstrap_delta_pp_from_columns(
                    merged,
                    numer_col="correct_min",
                    denom_col="correct_none",
                    seed_key=f"{model_id}|{task_id}|canon_min_clean",
                )
                selected = "full" if all(v >= -0.3 for v in [full_low]) else "min"
                rows.extend(
                    [
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_full",
                            "value": full_point,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_full_ci_low",
                            "value": full_low,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_full_ci_high",
                            "value": full_high,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_min",
                            "value": min_point,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_min_ci_low",
                            "value": min_low,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "no_harm_delta_pp_min_ci_high",
                            "value": min_high,
                        },
                        {
                            "ablation_name": "canon_compare",
                            "model_id": model_id,
                            "task_id": task_id,
                            "operator_name": "CLEAN",
                            "metric": "selected_policy",
                            "value": selected,
                        },
                    ]
                )

    out = pd.DataFrame(
        rows,
        columns=["ablation_name", "model_id", "task_id", "operator_name", "metric", "value"],
    )
    if not out.empty:
        out = out.sort_values(["ablation_name", "model_id", "task_id", "operator_name", "metric"]).reset_index(drop=True)
    return out


def _template_deltas_from_frame(
    frame: pd.DataFrame,
    *,
    model_id: str,
    task_id: str,
    template_id: str,
) -> dict[str, float] | None:
    chunk = frame[
        (frame["model_id"] == model_id)
        & (frame["task_id"] == task_id)
        & (frame["template_id"] == template_id)
        & (frame["canon_policy"] == "none")
        & (frame["operator_name"].isin(["CLEAN", *CORE_OPS]))
        & (frame["placement_seed_offset"] == 0)
    ]
    if chunk.empty:
        return None
    clean = chunk[chunk["operator_name"] == "CLEAN"]
    if clean.empty:
        return None
    acc_clean = float(clean["correct"].mean())
    out: dict[str, float] = {}
    for op in CORE_OPS:
        rows = chunk[chunk["operator_name"] == op]
        if rows.empty:
            return None
        out[op] = 100.0 * (float(rows["correct"].mean()) - acc_clean)
    return out


def _ranks_from_deltas(delta_by_op: dict[str, float]) -> dict[str, int]:
    ordered = sorted(CORE_OPS, key=lambda op: (float(delta_by_op[op]), op))
    return {op: i + 1 for i, op in enumerate(ordered)}


def _merge_canon_clean_rows(chunk: pd.DataFrame) -> pd.DataFrame | None:
    none_rows = chunk[chunk["canon_policy"] == "none"][
        ["example_id", "gold_label", "correct"]
    ].rename(columns={"correct": "correct_none"})
    full_rows = chunk[chunk["canon_policy"] == "full"][
        ["example_id", "correct"]
    ].rename(columns={"correct": "correct_full"})
    min_rows = chunk[chunk["canon_policy"] == "min"][
        ["example_id", "correct"]
    ].rename(columns={"correct": "correct_min"})
    if none_rows.empty or full_rows.empty or min_rows.empty:
        return None
    return none_rows.merge(full_rows, on="example_id", how="inner").merge(min_rows, on="example_id", how="inner")


def _bootstrap_delta_pp_from_columns(
    frame: pd.DataFrame,
    *,
    numer_col: str,
    denom_col: str,
    seed_key: str,
    b: int = 2000,
) -> tuple[float, float, float]:
    point = 100.0 * (float(frame[numer_col].mean()) - float(frame[denom_col].mean()))
    strata = [grp.index.to_numpy(dtype=int) for _label, grp in frame.groupby("gold_label", sort=True)]
    if not strata:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(stable_hash32(seed_key))
    samples = np.zeros(int(b), dtype=float)
    for i in range(int(b)):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        sampled = frame.loc[idx]
        samples[i] = 100.0 * (float(sampled[numer_col].mean()) - float(sampled[denom_col].mean()))
    return point, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


if __name__ == "__main__":
    main()
