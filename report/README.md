# Extended Final Report — Standalone LaTeX & Figure Bundle

This directory contains the reproducible LaTeX source, bibliography, prebuilt figures, compiled extended PDF, and CSV data extracts for **EE599_MOPD_Final_Report_Expanded.pdf**.

## Contents
- `main_expanded.tex`, `references.bib` — Two-column extended report source (6-page main body + Page 7 references).
- `EE599_MOPD_Final_Report_Expanded.pdf` — Compiled report PDF (also placed at repository root).
- `figures_expanded/*.{pdf,png}` — All 5 figures (pipeline schematic, math budget calibration, LR scaling, routing trade-offs/contrasts, and placement/update-density analysis).
- `data/*.csv` — Aggregate model scores (`model_scores.csv`), paired bootstrap contrasts (`paired_contrasts.csv`), 252-projection teacher weight-delta norms (`teacher_energy.csv`), and token-budget EOS curves (`budget_eos_curves.csv`).
- `scripts/generate_expanded_figures.py` — Relative-path figure script reading only `data/*.csv`.

## Reproduce Figures & PDF

```bash
python3 scripts/generate_expanded_figures.py
pdflatex -interaction=nonstopmode -halt-on-error main_expanded.tex
bibtex main_expanded
pdflatex -interaction=nonstopmode -halt-on-error main_expanded.tex
pdflatex -interaction=nonstopmode -halt-on-error main_expanded.tex
```
