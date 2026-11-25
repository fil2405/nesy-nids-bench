# scripts

Launchers of the experiments. Every launcher skips the runs that already have a result file, so a
stopped step resumes when the same command is launched again.

| Script | What it does |
|---|---|
| `check_env.py` | prints versions, GPU and RAM, and evaluates a tiny LTN formula |
| `tune_final.sh <dataset> <arm> [workers]` | search of one arm, then its 10 final seeds with the test part scored and the model saved |
| `tune_nslkdd.sh` | every NSL-KDD search in sequence |
| `final_cic.sh <dataset> <arm> [workers]` | final runs of one arm from its tuned configuration, with checks on data, GPU and knowledge base |
| `stress_run.sh '<pattern>' [workers]` | stress configurations matching a pattern; `CHECK_ONLY=1` only runs the checks |
| `stress_ltn.sh <dataset> <group> [workers]` | LTN-full stress groups (E3, E11, E13, weak base) |
| `saved_runs.sh <dataset> <models folder>` | saved final models: post-check, noise and evasion (E10), explanations (E17), operating point, cost curves, latency (E12) |
| `e13_time.sh <dataset>` | E13 timings: time per epoch against the number of axioms, one process |
| `make_tables.sh [results]` | every table of Chapter 10 and Appendix C into `results/tables`, then `tables.tar.gz` |
| `measure_block0.sh` | cost measurements used to plan the runs, not results |

The scripts expect the virtual environment to be active and run from any folder.
