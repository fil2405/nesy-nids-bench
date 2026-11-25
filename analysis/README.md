# analysis

Scripts that read the result files and write tables and figures. None of them trains a model, and
none reads the test part to choose anything.

**Tables of the thesis**

| Script | Output |
|---|---|
| `summarize_runs.py` | mean and deviation of every measure over the seeds |
| `compare_runs.py` | paired Wilcoxon tests, Holm, bootstrap, Friedman and Nemenyi, CD diagram |
| `stress_curves.py` | E7 and E8: score against the rows trained on, knowledge effect per level |
| `stress_tables.py` | E3, E4, E9, E11, E13 and the transfer |
| `saved_tables.py` | saved models: post-check (E12), noise and evasion (E10), explanations (E17), latency, operating point, cost curves |
| `seed_tables.py` | every seed, classes and C5 of the final runs (Appendix C) |
| `feature_dictionary.py` | feature dictionary and transfer schema (Appendix D) |
| `selected_values.py`, `epoch_cap_report.py`, `tuning_report.py` | selected hyperparameters, epoch cap, search summaries |
| `readme_figures.py` | figures of the repository README |

**Knowledge bases**: `axiom_candidates_*.py`, `axiom_tree_nslkdd.py` and `kb_train_stats.py` search
candidate conditions and measure support and confidence on training data only.

**Exploration and checks**: `eda_*.py`, `cic_sanity.py`, `test_gap_nslkdd.py`,
`common_network_report.py`, `measure_*.py` describe the data and the costs; their numbers are not
results of the thesis.

`bash scripts/make_tables.sh` runs every table script in one go.
