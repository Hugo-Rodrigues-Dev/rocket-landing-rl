# Rapport du projet : `make` produit build/rapport.pdf.
#   make            compile (tectonic si disponible, sinon latexmk + xelatex)
#   make donnees    télécharge les runs W&B, puis régénère l'annexe A et les figures (accès W&B requis)
#   make annexe     régénère l'annexe A depuis generated/runs.json (sans W&B)
#   make figures    régénère les figures depuis generated/runs.json (sans W&B)
#   make propre     supprime build/
# Les fichiers de generated/ sont versionnés : le PDF se compile sans accès à W&B.

TECTONIC := $(shell command -v tectonic 2>/dev/null)
LATEXMK := $(shell command -v latexmk 2>/dev/null)

.PHONY: pdf donnees telecharger annexe figures propre

pdf:
ifdef TECTONIC
	@mkdir -p build
	tectonic -X compile main.tex --outdir build --keep-logs
	@mv -f build/main.pdf build/rapport.pdf
else ifdef LATEXMK
	latexmk -xelatex -outdir=build -jobname=rapport main.tex
else
	@echo "Ni tectonic ni latexmk : voir README.md (installation)" && exit 1
endif

donnees: telecharger annexe figures

telecharger:
	uv run scripts/telecharger.py

annexe:
	uv run scripts/annexe.py

figures:
	uv run scripts/figures.py

propre:
	rm -rf build
