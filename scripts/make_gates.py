"""Run G1-G15 gate checks and emit a markdown report."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tasks.yaml", help="Task config path.")
    parser.add_argument("--schema-path", default="schemas/log_schema.json", help="Log schema path.")
    parser.add_argument("--analysis-plan", default="plans/analysis_plan.yaml", help="Analysis plan path.")
    parser.add_argument("--main-root", default="outputs/runs", help="Main runs root.")
    parser.add_argument("--ablations-root", default="outputs/runs/ablations", help="Ablations root.")
    parser.add_argument("--tables-dir", default="outputs/tables", help="Tables directory.")
    parser.add_argument("--figures-dir", default="figures", help="Figures directory.")
    parser.add_argument("--slices-dir", default="slices", help="Slices directory.")
    parser.add_argument("--gates-dir", default="outputs/gates", help="Gate output directory.")
    parser.add_argument("--cache-dir", default=None, help="Optional HF cache dir for replay.")
    parser.add_argument("--replay-size", type=int, default=100, help="Replay subset size (>=100).")
    parser.add_argument("--replay-tolerance", type=float, default=1e-5, help="Max abs score drift tolerance.")
    parser.add_argument(
        "--run-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to execute deterministic replay gate (G12).",
    )
    return parser.parse_args()


def _preload_torch_for_replay() -> None:
    # On this Windows stack, replay can fail with c10.dll init errors if torch
    # is imported only after numpy/pandas/pyarrow are already loaded.
    import torch  # noqa: F401


def main() -> None:
    args = parse_args()
    if bool(args.run_replay):
        _preload_torch_for_replay()
    from ria.analysis.gates_runner import run_all_gates, write_report

    payload = run_all_gates(
        config_path=args.config,
        schema_path=args.schema_path,
        analysis_plan_path=args.analysis_plan,
        main_root=args.main_root,
        ablations_root=args.ablations_root,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        slices_dir=args.slices_dir,
        gates_dir=args.gates_dir,
        cache_dir=args.cache_dir,
        replay_size=int(args.replay_size),
        replay_tolerance=float(args.replay_tolerance),
        run_replay=bool(args.run_replay),
    )
    report_path = write_report(payload, output_path=f"{args.gates_dir}/report.md")
    print(f"[make_gates] wrote {report_path}")
    if not payload.get("overall_pass", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
