# configs

One YAML file describes one run: dataset, split, model, knowledge base, network and training
settings, and the seeds. `python -m nesybench.run --config <file>` runs it and writes one result file
per seed.

| Files | Content |
|---|---|
| `<dataset>_<arm>.yaml` | base configuration of each arm, the starting point of its search; MLP-CE with weights uses `<dataset>_mlp_cw10.yaml` |
| `<dataset>_rules*.yaml` | rule-only arm, with the main knowledge base or a variant |
| `tuning/<dataset>_<arm>.yaml` | search space of each arm: 20 trials of a Latin hypercube, 3 tuning seeds (100-102) |
| `stress/` | configurations of E3, E4, E7, E8, E9, the transfer, E11 and E13, derived from the tuned ones |
| `measure_*.yaml` | cost checks run by `scripts/measure_block0.sh` to plan the experiments, not results |
| `example.yaml` | minimal configuration |

The tuned configuration of each arm, `tune_<dataset>_<arm>_best.yaml`, is written by the search into
`results/tuning/` and is not under version control. The stress configurations are generated from it by

```bash
python -m nesybench.stress --base results/tuning/tune_nslkdd_ltn_full_best.yaml --experiment e3
```

and keep its hyperparameters: nothing is tuned again. A stress file is named
`<dataset>_<arm>_tuned_<experiment>_<level>.yaml`, for instance
`cicids2017_ltn_full_tuned_e3_no_A1.yaml`.

Every configuration has `evaluate_test: false`; the final and stress launchers set it from the command
line, and the search refuses a configuration that scores the test part.
