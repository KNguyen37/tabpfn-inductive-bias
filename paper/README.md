# Final paper

`main.tex` is the body (Sections 1–8, under 8 pages), followed by references and `appendix.tex` (not counted).
Nhan's Explorer section (§6) is integrated from `final_report/nhan_part.tex`.

## Build
```bash
cd paper && latexmk -pdf main.tex      # or: tectonic main.tex
```
On Overleaf, upload `paper/`, `results/figures/` and `final_report/img/` keeping the relative paths
(`\graphicspath` in `main.tex` points to `figures/`, `../results/figures/` and `../final_report/img/`).

## Regenerate every number
```bash
.venv/bin/python scripts/acts_like_synth.py          # results/metrics/acts_like_synth.csv
.venv/bin/python scripts/paper_charts.py . paper/figures
.venv/bin/python scripts/paper_tables.py             # paper/tables/*.tex
```
Tables in `tables/` are generated; edit the script, not the `.tex`.

## Official IEEE VIS template
The layout approximates VIS with standard packages. To switch, copy the body of `main.tex` (abstract through
conclusion) into the VGTC `template.tex`, put the teaser in `\teaser{...}`, and keep `\bibliography{refs}` and
`\input{appendix}`.
