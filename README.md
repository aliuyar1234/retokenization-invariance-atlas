# RIA: Retokenization Invariance Atlas

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![Status](https://img.shields.io/badge/Status-Research%20Artifact-6f42c1.svg)
![Reproducibility](https://img.shields.io/badge/Reproducibility-Gated%20Pipeline-2ea44f.svg)
[![Release](https://img.shields.io/github/v/release/aliuyar1234/retokenization-invariance-atlas?label=Release)](https://github.com/aliuyar1234/retokenization-invariance-atlas/releases)
[![DOI](https://zenodo.org/badge/1160933517.svg)](https://doi.org/10.5281/zenodo.18682875)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://github.com/aliuyar1234/retokenization-invariance-atlas/raw/main/paper/ria-paper.pdf)

RIA is a deterministic evaluation framework for measuring how semantics-preserving formatting changes affect closed-form LLM QA outcomes. The project produces auditable evidence for tokenization sensitivity, robustness ablations, and mitigation behavior.

## Scope
RIA focuses on:
- deterministic, paired evaluation
- semantics-preserving perturbations
- no-truncation and semantics gates
- token-divergence and flip-rate diagnostics
- mitigation checks with explicit no-harm criteria

System-of-record specification:
- `docs/design/spec_v1_1.md`
- `docs/design/gates.md`
- `plans/analysis_plan.yaml`
- `schemas/log_schema.json`

## Repository Layout
- `ria/`: core evaluation and analysis modules
- `scripts/`: pipeline entrypoints (`run_main`, `run_ablations`, tables/figures/gates builders)
- `configs/`: run configuration (`configs/tasks.yaml`)
- `plans/`: precommitted analysis plan
- `schemas/`: output/logging schemas
- `slices/`: deterministic dataset slice definitions
- `paper/`: LaTeX manuscript source and paper assets
- `docs/design/`: specification, pseudocode, gates, figure contracts
- `tests/`: verification and regression tests

## Quickstart
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS
# source .venv/bin/activate

pip install -e .
```

## Pipeline Commands
| Command | Description |
| --- | --- |
| `make sanity` | Build initial run metadata scaffolding |
| `make slices` | Materialize deterministic dataset slices |
| `make run_modelA_main` | Main run for Gemma-2-2B |
| `make run_modelB_main` | Main run for Llama-3-8B |
| `make ablate_template_dependence` | G6 ablation |
| `make ablate_placement_robustness` | G7 ablation |
| `make ablate_canon_min_vs_full` | G8 ablation |
| `make tables` | Build manuscript table inputs |
| `make figs` | Build manuscript figure inputs |
| `make gates` | Compute and report acceptance gates |
| `make all` | End-to-end pipeline run |
| `make paper_assets` | Sync tables/figures into `paper/` |
| `make paper` | Compile manuscript PDF as `paper/ria-paper.pdf` |

## Paper Build
The manuscript source lives in `paper/`.

```bash
make paper_assets
make paper
```

Final PDF output:
- `paper/ria-paper.pdf`
- Direct download: `https://github.com/aliuyar1234/retokenization-invariance-atlas/raw/main/paper/ria-paper.pdf`

## Reproducibility Notes
- Gates and thresholds are defined in `docs/design/gates.md`.
- The deterministic workflow and non-negotiables are defined in `docs/design/spec_v1_1.md`.
- Generated run outputs are intentionally ignored via `.gitignore` to keep the repository clean; regenerate locally from scripts when needed.

## Citation
GitHub now provides a citation panel for this repo via `CITATION.cff`.

If you use this work, please cite:

```bibtex
@software{uyar2026ria,
  author       = {Uyar, Ali},
  title        = {RIA: Retokenization Invariance Atlas},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/aliuyar1234/retokenization-invariance-atlas}
}
```

For manuscript-level claims, also reference the paper source in `paper/` and the deterministic specification in `docs/design/spec_v1_1.md`.

## License
MIT License. See `LICENSE`.
