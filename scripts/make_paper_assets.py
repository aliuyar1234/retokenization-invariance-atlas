"""Build paper assets from generated figures, tables, and gate evidence."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import re

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", default="paper", help="Paper root directory.")
    parser.add_argument("--figures-dir", default="figures", help="Source figures directory.")
    parser.add_argument("--tables-dir", default="outputs/tables", help="Source CSV tables directory.")
    parser.add_argument("--gates-report", default="outputs/gates/report.md", help="Gate report path.")
    parser.add_argument("--gates-evidence-dir", default="outputs/gates/evidence", help="Gate evidence CSV directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paper_dir = Path(args.paper_dir)
    figures_src = Path(args.figures_dir)
    tables_src = Path(args.tables_dir)
    report_path = Path(args.gates_report)
    gates_evidence = Path(args.gates_evidence_dir)

    paper_figures = paper_dir / "figures"
    paper_tables = paper_dir / "tables"
    paper_figures.mkdir(parents=True, exist_ok=True)
    paper_tables.mkdir(parents=True, exist_ok=True)

    _copy_figures(figures_src=figures_src, paper_figures=paper_figures)
    _write_main_tables(
        tables_src=tables_src,
        gates_evidence=gates_evidence,
        gates_report=report_path,
        paper_tables=paper_tables,
    )
    print(f"[make_paper_assets] wrote figures to {paper_figures}")
    print(f"[make_paper_assets] wrote tables/macros to {paper_tables}")


def _copy_figures(*, figures_src: Path, paper_figures: Path) -> None:
    for idx in range(1, 8):
        for ext in ["pdf", "png"]:
            src = figures_src / f"fig{idx}.{ext}"
            if not src.exists():
                if idx <= 6:
                    raise FileNotFoundError(f"Missing required figure asset: {src}")
                continue
            dst = paper_figures / src.name
            shutil.copy2(src, dst)


def _write_main_tables(
    *,
    tables_src: Path,
    gates_evidence: Path,
    gates_report: Path,
    paper_tables: Path,
) -> None:
    main_results = pd.read_csv(tables_src / "main_results.csv")
    mitigation = pd.read_csv(tables_src / "mitigation.csv")

    g6 = pd.read_csv(gates_evidence / "g6_per_setting.csv")
    g7 = pd.read_csv(gates_evidence / "g7_per_setting.csv")
    g8 = pd.read_csv(gates_evidence / "g8_per_setting.csv")
    g10 = pd.read_csv(gates_evidence / "g10_per_setting.csv")

    gate_status = _parse_gate_status(gates_report)

    top_flip = main_results.sort_values("flip_rate", ascending=False).head(8).copy()
    top_flip["Model"] = top_flip["model_id"].map(_model_short)
    top_flip["Task"] = top_flip["task_id"].map(_task_short)
    top_flip["Op"] = top_flip["operator_name"]
    top_flip["Flip (%)"] = 100.0 * top_flip["flip_rate"].astype(float)
    top_flip["dAcc (pp)"] = top_flip["delta_acc_pp"].astype(float)
    _to_latex_table(
        frame=top_flip[["Model", "Task", "Op", "Flip (%)", "dAcc (pp)"]],
        path=paper_tables / "tab_top_flips.tex",
        caption="Top cells by flip-rate (template A, canon none).",
        label="tab:top-flips",
        float_fmt={"Flip (%)": "{:.2f}", "dAcc (pp)": "{:+.2f}"},
        column_format="lllrr",
    )

    g10_show = g10.copy()
    g10_show["Model"] = g10_show["model_id"].map(_model_short)
    g10_show["Task"] = g10_show["task_id"].map(_task_short)
    g10_show["Rho"] = g10_show["rho"].astype(float)
    g10_show["CI_Low"] = g10_show["ci_low"].astype(float)
    g10_show["Pass"] = g10_show["setting_pass"].map(lambda x: "Yes" if bool(x) else "No")
    _to_latex_table(
        frame=g10_show[["Model", "Task", "Rho", "CI_Low", "Pass"]],
        path=paper_tables / "tab_td_link.tex",
        caption="Per-setting TD-LCS to flip association (G10).",
        label="tab:td-link",
        float_fmt={"Rho": "{:.3f}", "CI_Low": "{:.3f}"},
        column_format="llrrc",
    )

    g6_show = g6.copy()
    g6_show["Model"] = g6_show["model_id"].map(_model_short)
    g6_show["Task"] = g6_show["task_id"].map(_task_short)
    g6_show["Rho"] = g6_show["rho"].astype(float)
    _to_latex_table(
        frame=g6_show[["Model", "Task", "Rho"]],
        path=paper_tables / "tab_template_dependence.tex",
        caption="Template A/B operator-rank stability (G6).",
        label="tab:template-dependence",
        float_fmt={"Rho": "{:.3f}"},
        column_format="llr",
    )

    g7_show = (
        g7.groupby("operator_name", as_index=False)
        .agg(
            PassCells=("cell_pass", "sum"),
            MaxRangeRIS=("range_ris", "max"),
            MaxRangeFlip=("range_flip", "max"),
        )
        .sort_values("operator_name")
    )
    g7_show["Operator"] = g7_show["operator_name"]
    g7_show["PassCells"] = g7_show["PassCells"].map(lambda v: f"{int(v)}/6")
    _to_latex_table(
        frame=g7_show[["Operator", "PassCells", "MaxRangeRIS", "MaxRangeFlip"]],
        path=paper_tables / "tab_placement_robustness.tex",
        caption="Placement robustness summary across seed offsets (G7).",
        label="tab:placement-robustness",
        float_fmt={"MaxRangeRIS": "{:.4f}", "MaxRangeFlip": "{:.4f}"},
        column_format="lcrr",
    )

    g8_show = g8.copy()
    g8_show["Model"] = g8_show["model_id"].map(_model_short)
    g8_show["Task"] = g8_show["task_id"].map(_task_short)
    _to_latex_table(
        frame=g8_show[["Model", "Task", "full_low_pp", "min_low_pp"]].rename(
            columns={
                "full_low_pp": "FullLow(pp)",
                "min_low_pp": "MinLow(pp)",
            }
        ),
        path=paper_tables / "tab_canon_noharm.tex",
        caption="No-harm CI lower bounds on clean inputs (G8).",
        label="tab:canon-noharm",
        float_fmt={
            "FullLow(pp)": "{:+.3f}",
            "MinLow(pp)": "{:+.3f}",
        },
        column_format="llrr",
    )

    gate_df = pd.DataFrame(gate_status, columns=["Gate", "Status", "Summary"]).copy()
    key_gates = ["G1", "G3", "G6", "G7", "G8", "G10", "G12", "G14"]
    gate_df = gate_df[gate_df["Gate"].isin(key_gates)].copy()
    meaning = {
        "G1": "No truncation",
        "G3": "Semantics invariance",
        "G6": "Template rank stability",
        "G7": "Placement robustness",
        "G8": "Canon no-harm",
        "G10": "TD->flip linkage",
        "G12": "Determinism replay",
        "G14": "Figure regeneration",
    }
    gate_df["Meaning"] = gate_df["Gate"].map(meaning).fillna("")
    _to_latex_table(
        frame=gate_df[["Gate", "Status", "Meaning"]],
        path=paper_tables / "tab_gate_status.tex",
        caption="Key gate outcomes.",
        label="tab:gate-status",
        column_format="ccl",
        position="htbp",
    )

    _write_key_macros(
        paper_tables=paper_tables,
        main_results=main_results,
        mitigation=mitigation,
        g6=g6,
        g7=g7,
        g8=g8,
        g10=g10,
    )


def _to_latex_table(
    *,
    frame: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    float_fmt: dict[str, str] | None = None,
    column_format: str | None = None,
    table_env: str = "table",
    resize: bool = False,
    position: str = "htbp",
) -> None:
    if float_fmt:
        frame = frame.copy()
        for col, fmt in float_fmt.items():
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce").map(
                    lambda v: fmt.format(v) if pd.notna(v) else "-"
                )
    tabular = frame.to_latex(
        index=False,
        escape=True,
        column_format=column_format,
        longtable=False,
    )
    if resize:
        tabular = "\\resizebox{\\columnwidth}{!}{%\n" + tabular + "}\n"
    tex = "\n".join(
        [
            f"\\begin{{{table_env}}}[{position}]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{5pt}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            tabular.rstrip(),
            f"\\end{{{table_env}}}",
            "",
        ]
    )
    path.write_text(tex, encoding="utf-8")


def _parse_gate_status(report_path: Path) -> list[tuple[str, str, str]]:
    text = report_path.read_text(encoding="utf-8")
    rows: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        if not line.startswith("| G"):
            continue
        if line.startswith("| Gate"):
            continue
        cols = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(cols) < 3:
            continue
        rows.append((cols[0], cols[1], cols[2]))
    return rows


def _write_key_macros(
    *,
    paper_tables: Path,
    main_results: pd.DataFrame,
    mitigation: pd.DataFrame,
    g6: pd.DataFrame,
    g7: pd.DataFrame,
    g8: pd.DataFrame,
    g10: pd.DataFrame,
) -> None:
    top = main_results.sort_values("flip_rate", ascending=False).iloc[0]
    max_flip_pct = 100.0 * float(top["flip_rate"])
    g6_median = float(g6["rho"].median())
    g6_min = float(g6["rho"].min())
    g7_o4 = int(g7[g7["operator_name"] == "O4"]["cell_pass"].sum())
    g7_o5 = int(g7[g7["operator_name"] == "O5"]["cell_pass"].sum())
    g7_range_ris = float(g7["range_ris"].max())
    g7_range_flip = float(g7["range_flip"].max())
    g8_full_low = float(g8["full_low_pp"].min())
    g8_min_low = float(g8["min_low_pp"].min())
    g10_pass = int(g10["setting_pass"].sum())
    g10_rho_min = float(g10["rho"].min())
    g10_rho_max = float(g10["rho"].max())
    rec_mean = float(mitigation["recoverability_full_clipped"].mean())

    lines = [
        f"\\renewcommand{{\\RIADataRows}}{{{len(main_results)}}}",
        f"\\renewcommand{{\\RIAMaxFlipPct}}{{{max_flip_pct:.2f}\\%}}",
        f"\\renewcommand{{\\RIAMaxFlipModel}}{{{_latex_escape(_model_short(str(top['model_id'])) )}}}",
        f"\\renewcommand{{\\RIAMaxFlipTask}}{{{_latex_escape(str(top['task_id']))}}}",
        f"\\renewcommand{{\\RIAMaxFlipOperator}}{{{_latex_escape(str(top['operator_name']))}}}",
        f"\\renewcommand{{\\RIAGSixMedianRho}}{{{g6_median:.3f}}}",
        f"\\renewcommand{{\\RIAGSixMinRho}}{{{g6_min:.3f}}}",
        f"\\renewcommand{{\\RIAGSevenOFourPass}}{{{g7_o4}/6}}",
        f"\\renewcommand{{\\RIAGSevenOFivePass}}{{{g7_o5}/6}}",
        f"\\renewcommand{{\\RIAGSevenMaxRangeRIS}}{{{g7_range_ris:.4f}}}",
        f"\\renewcommand{{\\RIAGSevenMaxRangeFlip}}{{{g7_range_flip:.4f}}}",
        f"\\renewcommand{{\\RIAGEightFullLow}}{{{g8_full_low:+.3f}}}",
        f"\\renewcommand{{\\RIAGEightMinLow}}{{{g8_min_low:+.3f}}}",
        f"\\renewcommand{{\\RIAGTenPass}}{{{g10_pass}/6}}",
        f"\\renewcommand{{\\RIAGTenRhoMin}}{{{g10_rho_min:.3f}}}",
        f"\\renewcommand{{\\RIAGTenRhoMax}}{{{g10_rho_max:.3f}}}",
        f"\\renewcommand{{\\RIARecMean}}{{{rec_mean:.3f}}}",
    ]
    (paper_tables / "key_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _model_short(model_id: str) -> str:
    if "gemma" in model_id.lower():
        return "Gemma2-2B"
    if "llama" in model_id.lower():
        return "Llama3-8B"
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


def _latex_escape(text: str) -> str:
    out = re.sub(r"([_%#&$])", r"\\\1", text)
    out = out.replace("^", "\\textasciicircum{}")
    return out


def _compact_summary(text: str, max_len: int = 54) -> str:
    s = str(text).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


if __name__ == "__main__":
    main()
