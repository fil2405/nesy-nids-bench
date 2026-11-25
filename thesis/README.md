# thesis

LaTeX source of *Benchmarking Neurosymbolic Approaches for Network Traffic Analysis*.

```bash
cd thesis
latexmk -pdf main.tex
```

`main.tex` includes the front matter of `parts/`, the eleven chapters of `chapters/` and the five
appendices of `back/`; the bibliography is `references.bib` and the figures are in `Images/`. Three
files are written by scripts and should not be edited by hand: `back/appendixC_seeds.tex`
(`analysis/seed_tables.py`), `back/appendixC_latency.tex` (`analysis/saved_tables.py latency`) and
`back/appendixD_tables.tex` (`analysis/feature_dictionary.py`).
