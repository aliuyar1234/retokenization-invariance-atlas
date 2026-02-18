"""Render Figure 1..6 (and optional Fig7) from generated tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ria.hotspot.fig7_hotspot import render as render_fig7
from ria.viz.common import analysis_plan_hash, format_run_ids, ordered_with_preference
from ria.viz.fig1_signature import render as render_fig1
from ria.viz.fig2_method import render as render_fig2
from ria.viz.fig3_ris_atlas import render as render_fig3
from ria.viz.fig4_ablations import render as render_fig4
from ria.viz.fig5_explanatory import render as render_fig5
from ria.viz.fig6_qualitative import render as render_fig6

DEFAULT_MODEL_ORDER = ["google/gemma-2-2b-it", "meta-llama/Meta-Llama-3-8B-Instruct"]
DEFAULT_TASK_ORDER = ["boolq", "arc_challenge", "mmlu_subset"]
DEFAULT_FAMILY_ORDER = ["quotes", "dashes", "whitespace_inject", "wrap"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-example", default="outputs/tables/per_example.parquet")
    parser.add_argument("--main-results", default="outputs/tables/main_results.csv")
    parser.add_argument("--ablations", default="outputs/tables/ablations.csv")
    parser.add_argument("--mitigation", default="outputs/tables/mitigation.csv")
    parser.add_argument("--analysis-plan", default="plans/analysis_plan.yaml")
    parser.add_argument("--g8-evidence", default="outputs/gates/evidence/g8_per_setting.csv")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--include-fig7",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render optional Fig7 hotspot map.",
    )
    return parser.parse_args()


def validate_gated_rows(per_example: pd.DataFrame) -> None:
    """Fail fast when rows violate mandatory gating conditions."""
    required = ["was_truncated", "semantics_violation"]
    missing = [col for col in required if col not in per_example.columns]
    if missing:
        raise ValueError(f"per_example.parquet missing gate columns: {', '.join(missing)}")
    truncated = int(per_example["was_truncated"].astype(bool).sum())
    sem_bad = int(per_example["semantics_violation"].astype(bool).sum())
    if truncated > 0:
        raise ValueError(f"Figure input invalid: found {truncated} rows with was_truncated=True.")
    if sem_bad > 0:
        raise ValueError(f"Figure input invalid: found {sem_bad} rows with semantics_violation=True.")


def main() -> None:
    args = parse_args()
    per_example_path = Path(args.per_example)
    main_results_path = Path(args.main_results)
    ablations_path = Path(args.ablations)
    mitigation_path = Path(args.mitigation)
    g8_path = Path(args.g8_evidence)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    for path in [per_example_path, main_results_path, ablations_path, mitigation_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    per_example = pd.read_parquet(per_example_path)
    main_results = pd.read_csv(main_results_path)
    ablations = pd.read_csv(ablations_path)
    mitigation = pd.read_csv(mitigation_path)
    g8 = pd.read_csv(g8_path) if g8_path.exists() else None

    validate_gated_rows(per_example)

    model_order = ordered_with_preference(per_example["model_id"].astype(str).unique(), DEFAULT_MODEL_ORDER)
    task_order = ordered_with_preference(per_example["task_id"].astype(str).unique(), DEFAULT_TASK_ORDER)
    family_order = ordered_with_preference(
        per_example["operator_family"].astype(str).unique(), DEFAULT_FAMILY_ORDER
    )
    run_ids = format_run_ids(per_example["run_id"].astype(str).tolist())
    plan_hash = analysis_plan_hash(args.analysis_plan)
    footer = f"run_id(s): {run_ids} | plan_hash: {plan_hash}"

    render_fig1(
        per_example,
        output_pdf=figures_dir / "fig1.pdf",
        output_png=figures_dir / "fig1.png",
        footer_text=footer,
        model_order=model_order,
        task_order=task_order,
        family_order=family_order,
    )
    render_fig2(
        output_pdf=figures_dir / "fig2.pdf",
        output_png=figures_dir / "fig2.png",
        footer_text=footer,
    )
    render_fig3(
        main_results,
        mitigation,
        output_pdf=figures_dir / "fig3.pdf",
        output_png=figures_dir / "fig3.png",
        footer_text=footer,
        model_order=model_order,
        task_order=task_order,
        g8_per_setting=g8,
    )
    render_fig4(
        ablations,
        per_example,
        output_pdf=figures_dir / "fig4.pdf",
        output_png=figures_dir / "fig4.png",
        footer_text=footer,
    )
    render_fig5(
        per_example,
        output_pdf=figures_dir / "fig5.pdf",
        output_png=figures_dir / "fig5.png",
        footer_text=footer,
    )
    render_fig6(
        per_example,
        output_pdf=figures_dir / "fig6.pdf",
        output_png=figures_dir / "fig6.png",
        footer_text=footer,
        task_order=task_order,
    )

    if bool(args.include_fig7):
        render_fig7(
            per_example,
            output_pdf=figures_dir / "fig7.pdf",
            output_png=figures_dir / "fig7.png",
            footer_text=footer,
            model_order=model_order,
            task_order=task_order,
        )

    print(f"[make_figures] wrote {figures_dir / 'fig1.pdf'}")
    print(f"[make_figures] wrote {figures_dir / 'fig2.pdf'}")
    print(f"[make_figures] wrote {figures_dir / 'fig3.pdf'}")
    print(f"[make_figures] wrote {figures_dir / 'fig4.pdf'}")
    print(f"[make_figures] wrote {figures_dir / 'fig5.pdf'}")
    print(f"[make_figures] wrote {figures_dir / 'fig6.pdf'}")
    if bool(args.include_fig7):
        print(f"[make_figures] wrote {figures_dir / 'fig7.pdf'}")


if __name__ == "__main__":
    main()
