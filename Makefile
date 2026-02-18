PYTHON ?= python
RIA_PAPER_JOBNAME ?= ria-paper

.PHONY: \
	sanity slices run_modelA_main run_modelB_main \
	ablate_template_dependence ablate_placement_robustness ablate_canon_min_vs_full \
	tables figs gates all \
	test lint smoke_ci paper_assets paper

sanity:
	$(PYTHON) -m scripts.make_sanity --config configs/tasks.yaml --output-root outputs/metadata

slices:
	$(PYTHON) -m scripts.make_slices --config configs/tasks.yaml

run_modelA_main:
	$(PYTHON) -m scripts.run_main \
		--model-id google/gemma-2-2b-it \
		--config configs/tasks.yaml \
		--template-id A \
		--operators CLEAN,O1,O2,O3,O4,O5,O6 \
		--canon-policies none,full \
		--backend hf \
		--data-mode dataset

run_modelB_main:
	$(PYTHON) -m scripts.run_main \
		--model-id meta-llama/Meta-Llama-3-8B-Instruct \
		--config configs/tasks.yaml \
		--template-id A \
		--operators CLEAN,O1,O2,O3,O4,O5,O6 \
		--canon-policies none,full \
		--backend hf \
		--data-mode dataset

ablate_template_dependence:
	$(PYTHON) -m scripts.run_ablations --ablation template_dependence

ablate_placement_robustness:
	$(PYTHON) -m scripts.run_ablations --ablation placement_robustness

ablate_canon_min_vs_full:
	$(PYTHON) -m scripts.run_ablations --ablation canon_compare

tables:
	$(PYTHON) -m scripts.make_tables

figs:
	$(PYTHON) -m scripts.make_figures

gates:
	$(PYTHON) -m scripts.make_gates

all: sanity slices run_modelA_main run_modelB_main ablate_template_dependence ablate_placement_robustness ablate_canon_min_vs_full tables figs gates
	@echo "[Phase 00] all complete"

test:
	@echo "[Phase 00] test placeholder"

lint:
	@echo "[Phase 00] lint placeholder"

smoke_ci:
	@echo "[Phase 00] smoke_ci placeholder"

paper_assets:
	$(PYTHON) -m scripts.make_paper_assets

paper:
	cd paper && RIA_PAPER_JOBNAME=$(RIA_PAPER_JOBNAME) latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
