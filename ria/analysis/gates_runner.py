"""Acceptance gates runner (G1-G15) for RIA v1.1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ria.analysis.aggregate import build_per_example_table, load_runs_dataframe, spearman_rho
from ria.analysis.plan_enforce import (
    PlanEnforcementError,
    enforce_primary_output,
    load_analysis_plan,
)
from ria.integrity.hashes import GLOBAL_SEED, sha256_sorted_example_ids, stable_hash32
from ria.integrity.option_tokens import metadata_file_sha256
from ria.logging.writer import validate_jsonl_file
from ria.ops.registry import CORE_OPS, OPERATOR_FAMILIES
from ria.prompts.templates import build_prompt, build_prompt_from_scope
from ria.scoring.logprob import score_options, select_replay_subset
from scripts.run_main import (
    _apply_canon_policy,
    _apply_operator_or_clean,
    _labels_for_task,
    _load_examples,
    _load_runtime,
)


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    passed: bool
    summary: str
    evidence: dict[str, Any]


def run_all_gates(
    *,
    config_path: str | Path = "configs/tasks.yaml",
    schema_path: str | Path = "schemas/log_schema.json",
    analysis_plan_path: str | Path = "plans/analysis_plan.yaml",
    main_root: str | Path = "outputs/runs",
    ablations_root: str | Path = "outputs/runs/ablations",
    tables_dir: str | Path = "outputs/tables",
    figures_dir: str | Path = "figures",
    slices_dir: str | Path = "slices",
    gates_dir: str | Path = "outputs/gates",
    cache_dir: str | Path | None = None,
    replay_size: int = 100,
    replay_tolerance: float = 1e-5,
    run_replay: bool = True,
) -> dict[str, Any]:
    plan = load_analysis_plan(analysis_plan_path)
    main_paths = [Path(main_root) / model_id / "main.jsonl" for model_id in sorted(plan.primary_models)]
    main_paths_existing = [path for path in main_paths if path.exists()]
    main_frame = load_runs_dataframe(main_paths_existing)
    if not main_frame.empty:
        main_frame = main_frame[
            main_frame["model_id"].isin(plan.primary_models)
            & main_frame["task_id"].isin(plan.primary_tasks)
        ].copy()

    template_path = Path(ablations_root) / "template_dependence.jsonl"
    placement_path = Path(ablations_root) / "placement_robustness.jsonl"
    canon_path = Path(ablations_root) / "canon_compare.jsonl"

    g1 = _g1_no_trunc(main_frame)
    g2 = _g2_paired(main_frame)
    g3 = _g3_sem(main_frame)
    g4 = _g4_scaffold(main_frame)
    g5 = _g5_option_metadata(
        sorted(plan.primary_models),
        gates_dir=Path(gates_dir),
        metadata_root=(Path(main_root).parent / "metadata"),
    )
    g6 = _g6_template(template_path, sorted(plan.primary_models), sorted(plan.primary_tasks))
    g7 = _g7_placement(placement_path, main_frame, sorted(plan.primary_models), sorted(plan.primary_tasks))
    g8, selected_policy = _g8_canon(canon_path, sorted(plan.primary_models), sorted(plan.primary_tasks))
    g9 = _g9_usefulness(
        canon_path=canon_path,
        selected_policy=selected_policy,
        models=sorted(plan.primary_models),
        tasks=sorted(plan.primary_tasks),
    )
    g10 = _g10_mechanism(main_frame, sorted(plan.primary_models), sorted(plan.primary_tasks))
    g11 = _g11_schema(main_paths_existing, Path(schema_path))
    g12 = _g12_replay(
        main_frame=main_frame,
        config_path=Path(config_path),
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        replay_size=replay_size,
        tolerance=replay_tolerance,
        run_replay=run_replay,
    )
    g13 = _g13_plan(Path(tables_dir), Path(analysis_plan_path))
    g14 = _g14_figs(Path(figures_dir))
    g15 = _g15_slices(Path(slices_dir))

    gates = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15]
    _write_gate_evidence_artifacts(gates=gates, gates_dir=Path(gates_dir))
    return {
        "overall_pass": all(g.passed for g in gates),
        "gates": [asdict(g) for g in gates],
    }


def write_report(payload: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    gates = [GateResult(**row) for row in payload.get("gates", [])]
    lines = [
        "# Gate Report",
        "",
        f"Overall: {'PASS' if payload.get('overall_pass') else 'FAIL'}",
        "",
        "| Gate | Status | Summary |",
        "|---|---|---|",
    ]
    for gate in gates:
        lines.append(f"| {gate.gate_id} | {'PASS' if gate.passed else 'FAIL'} | {gate.summary} |")
    lines.append("")
    lines.append("## Evidence")
    for gate in gates:
        lines.append("")
        lines.append(f"### {gate.gate_id}")
        if not gate.evidence:
            lines.append("- none")
            continue
        for key, value in sorted(gate.evidence.items(), key=lambda kv: kv[0]):
            lines.append(f"- `{key}`: {value}")
    output.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return output


def _g1_no_trunc(main_frame: pd.DataFrame) -> GateResult:
    if main_frame.empty:
        return GateResult("G1", False, "No main rows.", {})
    n_bad = int(main_frame["was_truncated"].astype(bool).sum())
    return GateResult("G1", n_bad == 0, f"truncated rows={n_bad}", {"rows": int(len(main_frame))})


def _g2_paired(main_frame: pd.DataFrame) -> GateResult:
    if main_frame.empty:
        return GateResult("G2", False, "No main rows.", {})
    required = {(op, canon) for op in ["CLEAN", *CORE_OPS] for canon in ["none", "full"]}
    focus = main_frame[
        main_frame["operator_name"].isin(["CLEAN", *CORE_OPS])
        & main_frame["canon_policy"].isin(["none", "full"])
        & (main_frame["placement_seed_offset"] == 0)
    ]
    missing = 0
    for _, chunk in focus.groupby(["task_id", "example_id", "model_id", "template_id"], sort=False):
        seen = {(str(r.operator_name), str(r.canon_policy)) for r in chunk.itertuples()}
        if required - seen:
            missing += 1
    return GateResult(
        "G2",
        missing == 0 and not focus.empty,
        f"missing groups={missing}",
        {"groups": int(focus.groupby(['task_id', 'example_id', 'model_id', 'template_id']).ngroups)},
    )


def _g3_sem(main_frame: pd.DataFrame) -> GateResult:
    if main_frame.empty:
        return GateResult("G3", False, "No main rows.", {})
    n_bad = int(main_frame["semantics_violation"].astype(bool).sum())
    return GateResult("G3", n_bad == 0, f"semantics violations={n_bad}", {})


def _g4_scaffold(main_frame: pd.DataFrame) -> GateResult:
    if main_frame.empty:
        return GateResult("G4", False, "No main rows.", {})
    bad = 0
    for _, chunk in main_frame.groupby(["task_id", "example_id", "model_id", "template_id"], sort=False):
        if chunk["options_block_sha256"].nunique(dropna=False) != 1:
            bad += 1
            continue
        if chunk["answer_marker_sha256"].nunique(dropna=False) != 1:
            bad += 1
            continue
    return GateResult("G4", bad == 0, f"bad groups={bad}", {})


def _g5_option_metadata(models: list[str], *, gates_dir: Path, metadata_root: Path | None = None) -> GateResult:
    root = metadata_root or Path("outputs/metadata")
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for model_id in models:
        path = root / model_id / "option_tokens.json"
        if not path.exists():
            missing.append(str(path))
            continue
        hashes[model_id] = metadata_file_sha256(path)
    gates_dir.mkdir(parents=True, exist_ok=True)
    manifest = gates_dir / "option_token_hashes.json"
    drift: list[str] = []
    baseline_created = False
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        for model_id, digest in hashes.items():
            if model_id in old and str(old[model_id]) != digest:
                drift.append(model_id)
    else:
        manifest.write_text(json.dumps(hashes, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        baseline_created = True
    passed = (not missing) and (not drift)
    summary = "metadata hash stable"
    if baseline_created:
        summary = "metadata baseline created"
    if not passed:
        summary = "metadata missing or drifted"
    return GateResult("G5", passed, summary, {"missing": missing, "drift_models": drift})


def _g6_template(template_path: Path, models: list[str], tasks: list[str]) -> GateResult:
    if not template_path.exists():
        return GateResult("G6", False, "template_dependence.jsonl missing", {"path": str(template_path)})
    frame = load_runs_dataframe([template_path])
    if frame.empty:
        return GateResult("G6", False, "template ablation rows empty", {})
    rhos: list[float] = []
    per_setting: list[dict[str, Any]] = []
    missing = 0
    for model_id in models:
        for task_id in tasks:
            da = _template_deltas(frame, model_id, task_id, "A")
            db = _template_deltas(frame, model_id, task_id, "B")
            if da is None or db is None:
                missing += 1
                per_setting.append(
                    {
                        "model_id": model_id,
                        "task_id": task_id,
                        "missing": True,
                    }
                )
                continue
            ra = _ranks(da)
            rb = _ranks(db)
            rho = float(spearman_rho([ra[op] for op in CORE_OPS], [rb[op] for op in CORE_OPS]))
            rhos.append(rho)
            per_setting.append(
                {
                    "model_id": model_id,
                    "task_id": task_id,
                    "rho": round(rho, 6),
                    "ranks_A": {op: int(ra[op]) for op in CORE_OPS},
                    "ranks_B": {op: int(rb[op]) for op in CORE_OPS},
                    "delta_acc_pp_A": {op: round(float(da[op]), 6) for op in CORE_OPS},
                    "delta_acc_pp_B": {op: round(float(db[op]), 6) for op in CORE_OPS},
                }
            )
    median = float(np.median(rhos)) if rhos else float("nan")
    min_rho = float(np.min(rhos)) if rhos else float("nan")
    passed = missing == 0 and len(rhos) == len(models) * len(tasks) and median >= 0.75 and min_rho >= 0.50
    return GateResult(
        "G6",
        passed,
        f"median={median:.3f}, min={min_rho:.3f}",
        {
            "rhos": [round(v, 6) for v in rhos],
            "per_setting": per_setting,
        },
    )


def _g7_placement(placement_path: Path, main_frame: pd.DataFrame, models: list[str], tasks: list[str]) -> GateResult:
    if not placement_path.exists():
        return GateResult("G7", False, "placement_robustness.jsonl missing", {"path": str(placement_path)})
    frame = load_runs_dataframe([placement_path])
    if frame.empty or main_frame.empty:
        return GateResult("G7", False, "placement or main rows missing", {})
    place = frame[
        (frame["template_id"] == "A")
        & (frame["canon_policy"] == "none")
        & (frame["operator_name"].isin(["O4", "O5"]))
        & (frame["placement_seed_offset"].isin([0, 1, 2, 3]))
    ]
    clean = main_frame[
        (main_frame["template_id"] == "A")
        & (main_frame["canon_policy"] == "none")
        & (main_frame["operator_name"] == "CLEAN")
        & (main_frame["placement_seed_offset"] == 0)
    ]
    clean_pred = {(str(r.model_id), str(r.task_id), str(r.example_id)): str(r.pred_label) for r in clean.itertuples()}
    counts = {"O4": 0, "O5": 0}
    per_setting: list[dict[str, Any]] = []
    for op in ["O4", "O5"]:
        for model_id in models:
            for task_id in tasks:
                rows = place[(place["operator_name"] == op) & (place["model_id"] == model_id) & (place["task_id"] == task_id)]
                ris_vals: list[float] = []
                flip_vals: list[float] = []
                seed_rows: list[dict[str, Any]] = []
                seed_example_sets: dict[int, set[str]] = {}
                for seed in [0, 1, 2, 3]:
                    srows = rows[rows["placement_seed_offset"] == seed]
                    if srows.empty:
                        seed_rows.append({"seed": seed, "missing": True})
                        continue
                    eids = set(str(v) for v in srows["example_id"])
                    seed_example_sets[seed] = eids
                    crows = clean[(clean["model_id"] == model_id) & (clean["task_id"] == task_id) & (clean["example_id"].isin(eids))]
                    if crows.empty:
                        seed_rows.append({"seed": seed, "missing_clean": True})
                        continue
                    acc_clean = float(crows["correct"].mean())
                    acc_pert = float(srows["correct"].mean())
                    ris = acc_pert / max(acc_clean, 1e-6)
                    ris_vals.append(ris)
                    flips: list[int] = []
                    for r in srows.itertuples():
                        base = clean_pred.get((str(r.model_id), str(r.task_id), str(r.example_id)))
                        if base is None:
                            continue
                        flips.append(1 if str(r.pred_label) != base else 0)
                    if flips:
                        flip = float(np.mean(flips))
                        flip_vals.append(flip)
                    else:
                        flip = float("nan")
                    seed_rows.append(
                        {
                            "seed": seed,
                            "n_examples": int(len(eids)),
                            "acc_clean": round(acc_clean, 6),
                            "acc_pert": round(acc_pert, 6),
                            "ris": round(ris, 6),
                            "flip": round(flip, 6) if not np.isnan(flip) else "nan",
                        }
                    )
                same_examples_across_seeds = len({frozenset(v) for v in seed_example_sets.values()}) <= 1 and len(seed_example_sets) == 4
                if len(ris_vals) == 4 and len(flip_vals) == 4:
                    range_ris = float(max(ris_vals) - min(ris_vals))
                    range_flip = float(max(flip_vals) - min(flip_vals))
                    if (range_ris <= 0.01) and (range_flip <= 0.01):
                        counts[op] += 1
                    cell_pass = (range_ris <= 0.01) and (range_flip <= 0.01) and same_examples_across_seeds
                else:
                    range_ris = float("nan")
                    range_flip = float("nan")
                    cell_pass = False
                per_setting.append(
                    {
                        "model_id": model_id,
                        "task_id": task_id,
                        "operator_name": op,
                        "range_ris": round(range_ris, 6) if not np.isnan(range_ris) else "nan",
                        "range_flip": round(range_flip, 6) if not np.isnan(range_flip) else "nan",
                        "same_examples_across_seeds": bool(same_examples_across_seeds),
                        "cell_pass": bool(cell_pass),
                        "seeds": seed_rows,
                    }
                )
    passed = counts["O4"] >= 5 and counts["O5"] >= 5
    return GateResult(
        "G7",
        passed,
        f"O4={counts['O4']}/6 O5={counts['O5']}/6",
        {
            "counts": counts,
            "per_setting": per_setting,
        },
    )


def _g8_canon(canon_path: Path, models: list[str], tasks: list[str]) -> tuple[GateResult, str]:
    if not canon_path.exists():
        return GateResult("G8", False, "canon_compare.jsonl missing", {"path": str(canon_path)}), "full"
    frame = load_runs_dataframe([canon_path])
    if frame.empty:
        return GateResult("G8", False, "canon rows empty", {}), "full"
    rows: list[dict[str, float | str]] = []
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
            merged = _merge_clean(chunk)
            if merged is None:
                return GateResult("G8", False, f"missing CLEAN canon rows for {model_id}/{task_id}", {}), "full"
            full_point, full_low, full_high = _delta_ci(
                merged,
                "correct_full",
                "correct_none",
                seed=_seed_from_parts(model_id, task_id, "full"),
            )
            min_point, min_low, min_high = _delta_ci(
                merged,
                "correct_min",
                "correct_none",
                seed=_seed_from_parts(model_id, task_id, "min"),
            )
            rows.append(
                {
                    "model_id": model_id,
                    "task_id": task_id,
                    "full_point_pp": round(full_point, 6),
                    "full_low_pp": round(full_low, 6),
                    "full_high_pp": round(full_high, 6),
                    "min_point_pp": round(min_point, 6),
                    "min_low_pp": round(min_low, 6),
                    "min_high_pp": round(min_high, 6),
                }
            )
    full_lows = [float(r["full_low_pp"]) for r in rows]
    min_lows = [float(r["min_low_pp"]) for r in rows]
    selected = "full" if all(v >= -0.3 for v in full_lows) else "min"
    selected_lows = full_lows if selected == "full" else min_lows
    passed = all(v >= -0.3 for v in selected_lows)
    return GateResult(
        "G8",
        passed,
        f"selected={selected}, selected_low_min_pp={min(selected_lows):.3f}, full_low_min_pp={min(full_lows):.3f}, min_low_min_pp={min(min_lows):.3f}",
        {
            "selected_policy": selected,
            "per_setting": rows,
        },
    ), selected


def _g9_usefulness(*, canon_path: Path, selected_policy: str, models: list[str], tasks: list[str]) -> GateResult:
    if not canon_path.exists():
        return GateResult("G9", False, "canon_compare.jsonl missing", {"path": str(canon_path)})
    frame = load_runs_dataframe([canon_path])
    if frame.empty:
        return GateResult("G9", False, "canon rows empty", {})
    counts: dict[str, int] = {}
    per_family: list[dict[str, Any]] = []
    for model_id in models:
        c = 0
        for family, ops in OPERATOR_FAMILIES.items():
            rows = _family_rows(frame, model_id=model_id, tasks=tasks, ops=list(ops), canon_policy=selected_policy)
            if not rows:
                per_family.append({"model_id": model_id, "family": family, "missing": True})
                continue
            df = pd.DataFrame(rows)
            point = _recoverability(df)
            ci_low, ci_high = _bootstrap_ci(
                df,
                _recoverability,
                seed=_seed_from_parts(model_id, family, selected_policy),
                b=2000,
            )
            family_pass = bool(point > 0.0 and ci_high > 0.0)
            if family_pass:
                c += 1
            per_family.append(
                {
                    "model_id": model_id,
                    "family": family,
                    "point": round(point, 6),
                    "ci_low": round(ci_low, 6),
                    "ci_high": round(ci_high, 6),
                    "family_pass": family_pass,
                }
            )
        counts[model_id] = c
    passed = any(v >= 2 for v in counts.values())
    return GateResult("G9", passed, f"family pass counts={counts}", {"counts": counts, "per_family": per_family})


def _g10_mechanism(main_frame: pd.DataFrame, models: list[str], tasks: list[str]) -> GateResult:
    if main_frame.empty:
        return GateResult("G10", False, "No main rows.", {})
    per = build_per_example_table(main_frame)
    focus = per[
        (per["template_id"] == "A")
        & (per["canon_policy"] == "none")
        & (per["operator_name"].isin(CORE_OPS))
    ]
    passed = 0
    per_setting: list[dict[str, Any]] = []
    for model_id in models:
        for task_id in tasks:
            chunk = focus[(focus["model_id"] == model_id) & (focus["task_id"] == task_id)]
            if chunk.empty:
                per_setting.append({"model_id": model_id, "task_id": task_id, "missing": True})
                continue
            rho = float(spearman_rho(chunk["td_lcs_scope"], chunk["flip"]))
            ci_low, _ci_high = _bootstrap_ci(
                chunk,
                lambda d: float(spearman_rho(d["td_lcs_scope"], d["flip"])),
                seed=_seed_from_parts(model_id, task_id, "g10"),
                b=1000,
            )
            setting_pass = bool(rho >= 0.2 and ci_low > 0.0)
            if setting_pass:
                passed += 1
            per_setting.append(
                {
                    "model_id": model_id,
                    "task_id": task_id,
                    "rho": round(rho, 6),
                    "ci_low": round(ci_low, 6),
                    "setting_pass": setting_pass,
                    "n_rows": int(len(chunk)),
                }
            )
    return GateResult(
        "G10",
        passed >= 4,
        f"passing settings={passed}/6",
        {"passing": passed, "per_setting": per_setting},
    )


def _g11_schema(main_paths: list[Path], schema_path: Path) -> GateResult:
    if not main_paths:
        return GateResult("G11", False, "No main files.", {})
    errs = 0
    rows = 0
    for path in main_paths:
        n, errors = validate_jsonl_file(path, schema_path)
        rows += int(n)
        errs += len(errors)
    return GateResult("G11", errs == 0 and rows > 0, f"errors={errs}", {"rows": rows})


def _g12_replay(
    *,
    main_frame: pd.DataFrame,
    config_path: Path,
    cache_dir: Path | None,
    replay_size: int,
    tolerance: float,
    run_replay: bool,
) -> GateResult:
    if not run_replay:
        return GateResult("G12", False, "Replay skipped.", {})
    source = main_frame[
        (main_frame["template_id"] == "A")
        & (main_frame["canon_policy"] == "none")
        & (main_frame["operator_name"].isin(["CLEAN", *CORE_OPS]))
        & (main_frame["placement_seed_offset"] == 0)
    ]
    subset = select_replay_subset(source.to_dict(orient="records"), size=max(100, replay_size))
    if len(subset) < 100:
        return GateResult("G12", False, f"subset too small ({len(subset)})", {})
    tasks = sorted({str(r["task_id"]) for r in subset})
    task_examples, _ = _load_examples(
        config_path=config_path,
        task_ids=tasks,
        data_mode="dataset",
        max_examples_per_task=None,
    )
    by_example = {task_id: {ex.example_id: ex for ex in exs} for task_id, exs in task_examples.items()}

    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in subset:
        by_model.setdefault(str(row["model_id"]), []).append(row)

    pred_bad = 0
    score_bad = 0
    max_diff = 0.0
    for model_id, rows in by_model.items():
        quant = str(rows[0].get("quantization", "none"))
        runtime = _load_runtime(
            model_id=model_id,
            backend="hf",
            quantization=quant,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        tokenizer = runtime["tokenizer"]
        model = runtime["model"]
        for row in rows:
            task_id = str(row["task_id"])
            ex_id = str(row["example_id"])
            ex = by_example[task_id][ex_id]
            clean = build_prompt(task_id=task_id, example=asdict(ex), template_id=str(row["template_id"]))
            op_scope, _ = _apply_operator_or_clean(
                task_id=task_id,
                example_id=ex_id,
                operator_name=str(row["operator_name"]),
                clean_scope=clean.scope_text,
                placement_seed_offset=int(row.get("placement_seed_offset", 0)),
            )
            scope = _apply_canon_policy(op_scope, canon_policy=str(row["canon_policy"]))
            prompt = build_prompt_from_scope(task_id=task_id, example=asdict(ex), scope_text=scope, template_id=str(row["template_id"]))
            labels = _labels_for_task(task_id)
            raw_ids = row.get("option_token_ids", [])
            option_token_ids = {label: [int(v) for v in raw_ids[i]] for i, label in enumerate(labels) if i < len(raw_ids)}
            score = score_options(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt.prompt_text,
                option_token_ids=option_token_ids,
                labels=labels,
            )
            if str(score.pred_label) != str(row.get("pred_label")):
                pred_bad += 1
            for i, v in enumerate(score.option_scores):
                if i >= len(row.get("option_scores", [])):
                    break
                d = abs(float(v) - float(row["option_scores"][i]))
                max_diff = max(max_diff, d)
                if d > tolerance:
                    score_bad += 1
    passed = pred_bad == 0 and score_bad == 0
    return GateResult("G12", passed, f"pred_bad={pred_bad}, score_bad={score_bad}, max_diff={max_diff:.2e}", {})


def _g13_plan(tables_dir: Path, plan_path: Path) -> GateResult:
    path = tables_dir / "main_results.csv"
    if not path.exists():
        return GateResult("G13", False, "main_results.csv missing", {"path": str(path)})
    frame = pd.read_csv(path)
    plan = load_analysis_plan(plan_path)
    observed_primary_metrics = {metric for metric in frame.columns if metric in plan.primary_metrics}
    if not observed_primary_metrics:
        return GateResult("G13", False, "no primary metrics present in main_results.csv", {})
    try:
        enforce_primary_output(
            plan,
            models=set(frame["model_id"].astype(str)),
            tasks=set(frame["task_id"].astype(str)),
            operators=set(frame["operator_name"].astype(str)),
            metrics=observed_primary_metrics,
            output_name=str(path),
        )
    except PlanEnforcementError as exc:
        return GateResult("G13", False, str(exc), {})
    return GateResult("G13", True, "analysis plan enforced", {})


def _g14_figs(figures_dir: Path) -> GateResult:
    missing = []
    empty = []
    for i in range(1, 7):
        path = figures_dir / f"fig{i}.pdf"
        if not path.exists():
            missing.append(str(path))
            continue
        if path.stat().st_size <= 0:
            empty.append(str(path))
    passed = len(missing) == 0 and len(empty) == 0
    summary = f"missing={len(missing)}, empty={len(empty)}"
    return GateResult("G14", passed, summary, {"missing": missing, "empty": empty})


def _g15_slices(slices_dir: Path) -> GateResult:
    checksums = slices_dir / "checksums.json"
    if not checksums.exists():
        return GateResult("G15", False, "checksums.json missing", {"path": str(checksums)})
    payload = json.loads(checksums.read_text(encoding="utf-8"))
    bad = 0
    for task_id, task_meta in payload.get("tasks", {}).items():
        path = slices_dir / f"{task_id}.json"
        if not path.exists():
            bad += 1
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        ids = [str(r["example_id"]) for r in rows]
        if len(ids) != int(task_meta.get("n_selected", -1)):
            bad += 1
            continue
        if sha256_sorted_example_ids(ids) != str(task_meta.get("sha256_sorted_example_ids")):
            bad += 1
    return GateResult("G15", bad == 0, f"slice mismatches={bad}", {})


def _template_deltas(frame: pd.DataFrame, model_id: str, task_id: str, template_id: str) -> dict[str, float] | None:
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


def _ranks(delta_by_op: dict[str, float]) -> dict[str, int]:
    ordered = sorted(CORE_OPS, key=lambda op: (float(delta_by_op[op]), op))
    return {op: i + 1 for i, op in enumerate(ordered)}


def _merge_clean(chunk: pd.DataFrame) -> pd.DataFrame | None:
    base = chunk[chunk["canon_policy"] == "none"][["example_id", "gold_label", "correct"]].rename(columns={"correct": "correct_none"})
    full = chunk[chunk["canon_policy"] == "full"][["example_id", "correct"]].rename(columns={"correct": "correct_full"})
    cmin = chunk[chunk["canon_policy"] == "min"][["example_id", "correct"]].rename(columns={"correct": "correct_min"})
    if base.empty or full.empty or cmin.empty:
        return None
    return base.merge(full, on="example_id", how="inner").merge(cmin, on="example_id", how="inner")


def _delta_ci(df: pd.DataFrame, numer_col: str, denom_col: str, *, seed: int) -> tuple[float, float, float]:
    point = 100.0 * (float(df[numer_col].mean()) - float(df[denom_col].mean()))
    samples = _bootstrap_samples(
        frame=df,
        metric_fn=lambda d: 100.0 * (float(d[numer_col].mean()) - float(d[denom_col].mean())),
        b=2000,
        seed=seed,
    )
    return point, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def _family_rows(frame: pd.DataFrame, *, model_id: str, tasks: list[str], ops: list[str], canon_policy: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id in tasks:
        task = frame[
            (frame["model_id"] == model_id)
            & (frame["task_id"] == task_id)
            & (frame["template_id"] == "A")
            & (frame["placement_seed_offset"] == 0)
            & (frame["canon_policy"].isin(["none", canon_policy]))
            & (frame["operator_name"].isin(["CLEAN", *ops]))
        ]
        clean = task[(task["operator_name"] == "CLEAN") & (task["canon_policy"] == "none")][["example_id", "gold_label", "correct"]].rename(columns={"correct": "clean_correct"})
        for op in ops:
            pert = task[(task["operator_name"] == op) & (task["canon_policy"] == "none")][["example_id", "correct"]].rename(columns={"correct": "pert_correct"})
            canon = task[(task["operator_name"] == op) & (task["canon_policy"] == canon_policy)][["example_id", "correct"]].rename(columns={"correct": "canon_correct"})
            if clean.empty or pert.empty or canon.empty:
                continue
            merged = clean.merge(pert, on="example_id", how="inner").merge(canon, on="example_id", how="inner")
            for r in merged.itertuples():
                rows.append(
                    {
                        "gold_label": str(r.gold_label),
                        "clean_correct": float(r.clean_correct),
                        "pert_correct": float(r.pert_correct),
                        "canon_correct": float(r.canon_correct),
                    }
                )
    return rows


def _recoverability(df: pd.DataFrame) -> float:
    a = float(df["clean_correct"].mean())
    b = float(df["pert_correct"].mean())
    c = float(df["canon_correct"].mean())
    return float((c - b) / (a - b + 1e-6))


def _bootstrap_ci(frame: pd.DataFrame, metric_fn: Callable[[pd.DataFrame], float], *, seed: int, b: int) -> tuple[float, float]:
    samples = _bootstrap_samples(frame=frame, metric_fn=metric_fn, b=b, seed=seed)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def _bootstrap_samples(*, frame: pd.DataFrame, metric_fn: Callable[[pd.DataFrame], float], b: int, seed: int) -> np.ndarray:
    if frame.empty:
        return np.array([float("nan")], dtype=float)
    strata = [grp.index.to_numpy(dtype=int) for _label, grp in frame.groupby("gold_label", sort=True)]
    if not strata:
        return np.array([float("nan")], dtype=float)
    seed_u32 = (GLOBAL_SEED ^ (int(seed) & 0xFFFFFFFF)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed_u32)
    out = np.zeros(int(b), dtype=float)
    for i in range(int(b)):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        out[i] = float(metric_fn(frame.loc[idx]))
    return out


def _seed_from_parts(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int(stable_hash32(text))


def _write_gate_evidence_artifacts(*, gates: list[GateResult], gates_dir: Path) -> None:
    evidence_dir = gates_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for gate in gates:
        payload = {
            "gate_id": gate.gate_id,
            "passed": gate.passed,
            "summary": gate.summary,
            "evidence": _json_safe(gate.evidence),
        }
        (evidence_dir / f"{gate.gate_id.lower()}.json").write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        if isinstance(gate.evidence, dict):
            if isinstance(gate.evidence.get("per_setting"), list):
                frame = pd.DataFrame(gate.evidence["per_setting"])
                frame.to_csv(evidence_dir / f"{gate.gate_id.lower()}_per_setting.csv", index=False)
            if isinstance(gate.evidence.get("per_family"), list):
                frame = pd.DataFrame(gate.evidence["per_family"])
                frame.to_csv(evidence_dir / f"{gate.gate_id.lower()}_per_family.csv", index=False)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        if np.isposinf(value):
            return "inf"
        if np.isneginf(value):
            return "-inf"
    return value
