# nesy-nids-bench

**Benchmarking neurosymbolic approaches for network traffic analysis.**

This repository holds the code, the knowledge bases, the configurations and the LaTeX source of the
bachelor's thesis *Benchmarking Neurosymbolic Approaches for Network Traffic Analysis* (Filippo Falzone,
University of Catania, 2026). It compares a detector trained with **Logic Tensor Networks (LTN)** and
domain axioms against matched machine-learning and deep-learning baselines, on three intrusion
detection datasets, along three axes: detection quality, computational cost and usability.

The question is not whether a neurosymbolic detector can work, but **when it is worth its extra
complexity**. Every arm shares features, preprocessing and tuning budget, the four neural arms share
the same network, every result is repeated over ten seeds, and the confirmatory comparisons are fixed
before the runs.

## At a glance

| | |
|---|---|
| **Arms** | rule-only, MLP-CE without and with class weights, 1D-CNN, LTN-sup, LTN-full, Random Forest, XGBoost |
| **Datasets** | NSL-KDD, CIC-IDS2017 (corrected version of Liu et al., 2022), CIC-DDoS2019 |
| **Protocol** | 20 tuning trials per arm, 10 final seeds, selection on validation only, test part scored once |
| **Statistics** | Wilcoxon signed-rank on 5 planned pairs per dataset with Holm correction, bootstrap intervals, Friedman and Nemenyi |
| **Neurosymbolic measures (C5)** | axiom-level satisfaction and domain-rule violation rate, for every arm |
| **Experiments** | E1 to E17: batch quality, axiom ablation, logic settings, label scarcity, imbalance, unseen attacks, transfer, noise and evasion, degraded knowledge, cost, effort, explanations |

## Main findings

- With architecture, features and tuning budget matched, the domain axioms show **no demonstrated
  effect on the macro-F1**: LTN-full minus LTN-sup is +0.008, +0.015 and +0.002 on the three datasets,
  positive on all three and significant on none after Holm.
- The LTN loss without any domain axiom costs 0.047 and 0.021 macro-F1 against MLP-CE with weights on
  NSL-KDD and CIC-IDS2017. On CIC-IDS2017 both tree ensembles are ahead of every network.
- With few labels, thinned rare classes or held-out attacks the knowledge does not help. Shifted
  thresholds, a swapped target or more weight on the axioms change LTN-full by about a point at most.
- The one place where knowledge matters is the **transfer from CIC-IDS2017 to CIC-DDoS2019**: no
  learned model transfers (best macro-F1 0.48), while a single axiom that states the UDP flood
  mechanism reaches 0.918 when read at inference.
- Each added axiom costs about 2 to 4 % of a training epoch, and at inference an LTN-trained network
  costs the same as an MLP, 1.3 to 2.2 ms per call with one row on a laptop CPU.
- A rule's **precision on the test part** proved the most informative rule-level signal: the two
  axioms extracted from training data are the ones that fail on new data.

<p align="center">
  <img src="docs/figures/macro_f1.png" width="100%" alt="Test macro-F1 of the final runs per arm and dataset, mean and sample deviation over ten seeds">
</p>

*Test macro-F1 of the final runs, mean ± sample deviation over seeds 0-9. The rule-only arm (0.28,
0.42 and 0.92) is left out to keep the scales readable.*

<table>
<tr>
<td width="50%"><img src="docs/figures/cost_nslkdd.png" alt="Cost curves of NSL-KDD"></td>
<td width="50%"><img src="docs/figures/e13_cost.png" alt="Time per epoch of LTN-full against added axiom copies"></td>
</tr>
<tr>
<td><em>Cost curves of NSL-KDD, attacks against Normal: the trees have the lowest expected cost over
most of the range, and the two LTN arms lie with the MLP arms.</em></td>
<td><em>E13: time per epoch of LTN-full as copies of one axiom are added, ratio to the base knowledge
base, one process on the laptop.</em></td>
</tr>
</table>

The figures are drawn by `analysis/readme_figures.py` from the values of the thesis tables; the full
tables, with every seed, interval and test, are in Chapter 10 and Appendix C of the thesis.

## How the benchmark works

```mermaid
flowchart LR
    A[Dataset loader] --> B[Split<br/>train / validation / test]
    B --> C[Preprocessing<br/>fitted on train]
    C --> D[Arm<br/>fit with selection on validation]
    K[(Knowledge base<br/>YAML, versioned)] --> D
    K --> E
    D --> E[Scoring<br/>quality, C5, cost]
    E --> F[(One JSON result<br/>per config and seed)]
    F --> G[analysis/<br/>tests, tables, figures]
```

- **One run = one configuration + one seed = one result file.** Every table is rebuilt from the
  result files, never edited by hand.
- **Knowledge as an experiment factor.** A knowledge base is a versioned YAML file; ablations,
  threshold shifts and copies are derived from it at run time and recorded in the result, while C5 is
  always measured against the original file.
- **LTN-full** trains the shared network on one supervised axiom per class and on the domain axioms,
  `loss = 1 - ((1 - w) * SatAgg_sup + w * SatAgg_domain)`, with the Reichenbach implication and the
  pMeanError aggregator. At inference it is a plain network.
- **Post-check.** Any trained model can be followed by the knowledge base read on the raw flow, either
  to annotate an alert with the rules that fire (explanations, E17) or to enforce them (E12).

An axiom of `kb/cicddos2019_v1.yaml`:

```yaml
- id: A1
  group: dos            # kind of knowledge: dos | dataset | domain
  origin: mechanism     # mechanism | data | internship
  target: DDoS
  train: {support: 0.902, confidence: 0.999, benign_hit: 305}
  all:                  # conjunction of conditions on raw columns
    - {col: Protocol, op: eq, value: udp}
    - {col: Total Backward Packets, op: le, tau: 0.5, s: 0.1}
```

## Experiments

| Id | Question | Datasets |
|---|---|---|
| E1 | Does the corrected protocol change the usual NSL-KDD reading? | NSL-KDD |
| E2, E5, E6 | Detection quality of every arm, batch, 10 seeds | one per dataset |
| E3 | Where does the knowledge act? Removal of one axiom or group | all |
| E4 | Sensitivity to the logic: exponent p, weight w, crisp conditions, widths | NSL-KDD, CIC-IDS2017 |
| E7 | Label scarcity: stratified fractions of the training part | all |
| E8 | Imbalance: rare classes thinned to 10, 25 and 50 % | all |
| E9 | Unseen attacks: held-out labels, Portmap, transfer CIC-IDS2017 to CIC-DDoS2019 | CIC datasets |
| E10 | Noise on the raw columns and a rule-aware evasion | all |
| E11 | Degraded knowledge: thresholds shifted by percentile points, a swapped target | all |
| E12 | Inference latency of the saved models, with and without the post-check | all |
| E13 | Training cost against the number of axioms | all |
| E14, E15 | Streaming throughput and detection delay: protocol specified, not run | CIC-IDS2017 |
| E16 | Effort of writing and changing the knowledge bases (estimate) | all |
| E17 | Explanations: coverage, faithfulness, conciseness | all |

The streaming pipeline of E14 and E15 is designed in Chapters 7 and 8 of the thesis and left to future
work; the batch side already saves models, transformers and the post-check in a form a service can load.

## Repository layout

```
src/nesybench/      the library
  data/             loaders, split strategies, preprocessing, transfer schema
  logic/            knowledge base format, LTN semantics, KB edits, C5, post-check
  models/           rule-only, Random Forest, XGBoost, MLP-CE, 1D-CNN, LTN-sup, LTN-full
  run.py            one configuration, one result file per seed
  tune.py           search with the same budget for every arm
  stress.py         configurations of the stress experiments from a tuned one
  compare.py        Wilcoxon, Holm, bootstrap, Friedman, Nemenyi
  saved_eval.py     saved models: post-check, perturbations, explanations
  operating.py      operating point fixed on validation, cost curves
  latency.py        inference latency
configs/            base configurations, search spaces (tuning/), stress runs (stress/)
kb/                 knowledge bases and the effort estimates
scripts/            launchers for searches, final runs, stress runs, saved models, tables
analysis/           tables and figures from the result files, and the axiom searches
tests/              unit and integration tests
docs/figures/       figures of this README
thesis/             LaTeX source of the thesis
data/, results/     datasets and result files, not under version control
```

Each of `configs/`, `kb/`, `scripts/`, `analysis/` and `thesis/` has its own README.

## Setup

Linux or WSL2 (tested on Debian), Python 3.11 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt && pip install -e . --no-deps
python scripts/check_env.py      # versions, GPU, RAM and a tiny LTN formula
python -m pytest tests           # tests that need a missing dataset are skipped
```

`requirements.lock` pins the versions used on the laptop. On WSL2, TensorFlow may not find
`libcusolver`; the fix adds the NVIDIA libraries of the venv to `LD_LIBRARY_PATH` once:

```bash
NV=$(python -c "import nvidia,os;print(':'.join(os.path.join(p,d,'lib') for p in nvidia.__path__ for d in os.listdir(p) if os.path.isdir(os.path.join(p,d,'lib'))))")
echo "export LD_LIBRARY_PATH=$NV:\$LD_LIBRARY_PATH" >> .venv/bin/activate
```

## Data

The datasets go in `data/raw/`, or in the folder named by `NESYBENCH_DATA`:

| Folder | Dataset | Source |
|---|---|---|
| `nsl-kdd/` | `KDDTrain+.txt`, `KDDTest+.txt` | [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/nsl.html) |
| `cic-ids2017-improved/` | the five daily CSV files of the corrected version | Liu et al., *Error Prevalence in NIDS datasets*, IEEE CNS 2022 |
| `cic-ddos2019/` | the two daily archives | [Canadian Institute for Cybersecurity](https://unb.ca/cic/datasets/ddos-2019.html) |

On the first read the CIC loaders write a cleaned Parquet table to `data/interim/` and reuse it
afterwards. Splits are never stored: they are rebuilt from the seed.

## Running

A single run:

```bash
python -m nesybench.run --config configs/nslkdd_ltn_full.yaml --seeds 0 1
```

Each seed writes `results/<run_id>_seed<seed>.json` with configuration, versions, commit, timings,
training history and metrics per part, including the C5 report. The test part is scored only with
`--evaluate-test` or `evaluate_test: true`, and the tuning routine refuses a configuration that
scores it.

The full pipeline of the thesis:

```bash
# search (20 trials x 3 seeds), then the 10 final seeds with test scored and model saved
bash scripts/tune_final.sh <dataset> <arm> [workers]
bash scripts/final_cic.sh <dataset> rule_only

# stress experiments E3, E4, E7-E9, E11, E13; CHECK_ONLY=1 validates data and KBs first
CHECK_ONLY=1 bash scripts/stress_run.sh '<pattern>'
bash scripts/stress_run.sh '<pattern>' [workers]

# saved models: post-check, E10, E17, operating point, cost curves, latency
bash scripts/saved_runs.sh <dataset> <models folder>

# E13 timings, one process on an idle machine
bash scripts/e13_time.sh <dataset>

# every table of Chapter 10 and Appendix C
bash scripts/make_tables.sh [results]
```

`<dataset>` is `nslkdd`, `cicids2017` or `cicddos2019`; `<arm>` is one of `mlp_noweights`,
`mlp_weights`, `cnn`, `ltn_sup`, `ltn_full`, `rf`, `xgb`. Every launcher skips the runs that already have
a result file, so a stopped step resumes when launched again. Appendix E of the thesis maps every table
to the file that `make_tables.sh` writes.

## Hardware

| | Training (S1) | Evaluation and timings (L1) |
|---|---|---|
| Machine | rented servers, Hetzner and Runpod | ASUS TUF Dash F15 FX517ZC |
| CPU | AMD EPYC, 48 vCPU | Intel Core i7-12650H |
| RAM | 192 GB | 16 GB, 12 GB to WSL2 |
| GPU | NVIDIA RTX A6000, 48 GB | NVIDIA GeForce RTX 3050 Laptop, 4 GB |

Searches, final runs and stress runs ran on S1; evaluations of saved models, latency and the E13
timings ran on L1. Times are compared only within one machine.

## Reproducibility notes

- Runs are deterministic on one machine: two runs of one configuration and seed give the same
  macro-F1 and select the same epoch. Nothing is claimed across machines or library versions.
- The result files and the saved models are not in the repository; they are available from the
  author on request. Without them, every table needs the runs above.
- The runs on S1 record the commit as unknown, since the code there was not a git checkout; a series
  is identified by its date and by the configuration and versions stored in each result file.

## Thesis

`thesis/` holds the LaTeX source; `thesis/README.md` explains how to build it. To cite the work:

```bibtex
@thesis{falzone2026nesybench,
  author = {Falzone, Filippo},
  title  = {Benchmarking Neurosymbolic Approaches for Network Traffic Analysis},
  school = {University of Catania},
  type   = {Bachelor's thesis},
  year   = {2026}
}
```
