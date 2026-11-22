#!/usr/bin/env bash
# Reproduit tous les résultats et recompile le rapport. À lancer depuis la racine du dépôt.
set -e
cd simulation/python
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python run_axe2.py            # axe 2 : ~2 min sur un CPU (données synthétiques, graine 42)
python calculs.py             # bilan énergétique, antenne, liaison, SAR
cd ../../report
latexmk -pdf rapport.tex      # nécessite texlive-lang-french et texlive-latex-extra
