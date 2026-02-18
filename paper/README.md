# RIA paper (LaTeX source)

## Compile
From the repo root:

```bash
make paper
```

`make paper` runs `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` inside `paper/` and produces `ria-paper.pdf` even when the build runs from outside that directory. You can still run `latexmk ...` manually from within `paper/`, but `make paper` already injects `RIA_PAPER_JOBNAME` for you. Override the name (e.g., for dated bundles) by setting `RIA_PAPER_JOBNAME` before invoking the target.

## Notes
- Figures and tables are vendored under `figures/` and `tables/`.
- Bibliography is in `references.bib`.
- `paper/latexmkrc` respects `RIA_PAPER_JOBNAME` (default `ria-paper`) so the PDF output stays descriptive even when Latexmk is invoked from CI or another directory.
