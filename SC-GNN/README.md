# When and How Does Effective Resistance Help Graph Neural Networks?

Code, preregistrations, deviation logs and per-seed results for the paper
*When and How Does Effective Resistance Help Graph Neural Networks? From
Spanning-Tree Message Passing to Learnable Pairwise Conductances*
(Rahmati and Najafinia).

Every experiment ran in a numbered round `results_vN/`. Before each round, a
`PREREGISTRATION.md` froze the models, seeds, comparisons and success
criteria. Changes made during a run are logged in `deviations.md`, and results
are never overwritten. Each folder's `SUMMARY.md` is generated from the
per-seed JSON files in the same folder.

## Where each result in the paper comes from

| Paper | Content | Folder | Runner |
|---|---|---|---|
| Table 1, cycle task | Spanning-tree message weights, synthetic barrier | `results_v7` | `scripts/run_v7_all.py` |
| Table 1, OPF | OPFData case118 / case500 | `results_v5` | `scripts/run_opf_scaling_v5.py` |
| Table 1, PowerGraph | IEEE24, step-matched audit | `results_v6` | `scripts/run_low_data_v6.py` |
| Table 1, NCI1 | TUDataset NCI1 | `results_v8` | `scripts/run_v8_all.py` |
| Table 2 | I2-GNN substructure counting, ZINC-12k | `results_v10` | `scripts/run_v10_all.py` |
| Table 3, ZINC replication | rd vs GINE+RWSE / GPS+RWSE | `results_v12` | `scripts/run_v12_all.py` |
| Table 3, Peptides-struct | Pair GNN variants, Graphormer-GD adaptation | `results_v15`, `results_v18` | `scripts/run_v15_all.py`, `scripts/run_v18_all.py` |
| Table 3, ogbg-molhiv | Pair GNN variants | `results_v18` | `scripts/run_v18_all.py` |
| Table 4 | Learned conductances and controls | `results_v11` | `scripts/run_v11_all.py` |
| Table 5 | Exact vs JL+PCG resistance, time and memory | `results_v16` | `scripts/run_v16_all.py` |
| Table 6 | GRIT (+ resistance) on ZINC-12k | `results_v13` | `scripts/run_v13_all.py` |
| Attribution table (ZINC-12k: pair/node ablation, walk-count controls) | Stage A of V19 | `results_v19` | `scripts/run_v19_all.py` |
| Figure 1, Sec. 5.2 gradients | Conductance diagnostics | `results_v17` | `scripts/run_v17.py`, `scripts/make_paper_figure1.py` |
| Post-hoc tables (decoy-centrality signal, walk reconstruction), statistics of T, confidence intervals | Exact CPU computations, no training | `results_paper_v2` | `scripts/paper_v2_analyses.py` |

Folders `results`, `results_v2` to `results_v4`, `results_v9` and `results_v14`
hold earlier exploratory rounds that the paper does not use as evidence.

`results_v19` also preregisters a second stage (three models under a published
training recipe). That stage is not finished and is not part of the paper.

## Tests

```bash
pip install -r requirements.txt   # install PyTorch for your platform first
PYTHONPATH=src pytest tests
```

`tests/test_paper_theory.py` and `tests/test_paper_theory_v2.py` check every
statement in Section 3 of the paper against the implementation in float64 and,
where feasible, against brute-force enumeration of spanning trees. It covers the closed-form derivative of
spanning centrality, the conservation lemma, the cycle and clique formulas,
and a finite-difference `gradcheck` of the differentiable resistance layer.
It runs on CPU in a few seconds.

## Running a round

Each round is a single resumable driver. It checkpoints every epoch, skips
completed seeds and can be stopped and restarted at any time. All runs used
seeds 42-51 (or the seeds named in the preregistration) on one RTX 5060 Ti.
For example:

```bash
python scripts/run_v18_all.py
```

On Windows, `Resume_V15.cmd` to `Resume_V18.cmd` start rounds 15 to 18 and
`Pause_*.cmd` pause them between epochs. Read the round's `README.md` or
`RUN_V*.md` for dataset downloads and its smoke test.

## Earlier exploratory experiments

The sections below document the first rounds (traffic, TUDataset,
PascalVOC-SP, CLRS bridges). They are kept for completeness.

## Windows / RTX 5060 Ti setup

Run these commands from PowerShell in the repository root:

```powershell
.\setup.ps1
.\download_datasets.ps1
.\run_tests.ps1
.\run_smoke.ps1
```

`setup.ps1` creates `.venv` and installs the official CUDA 13.0 PyTorch wheel.
It does not modify the global CPU-only PyTorch installation.

## Experiments

PascalVOC-SP long-range node classification with sparse approximate spanning
marginals:

```powershell
.\run_pascal_voc_sp_smoke.ps1
.\run_pascal_voc_sp.ps1 -Resume
```

The approximation uses deterministic random projections and differentiable
preconditioned conjugate-gradient Laplacian solves. It avoids dense Laplacian
construction and is checked against exact Cholesky marginals in the correctness
suite. Completed seeds and every active epoch are resumable.

Official CLRS out-of-distribution bridge detection (train on 16 nodes, test on
64 nodes) uses an isolated exporter environment so JAX/TensorFlow do not alter
the PyTorch experiment environment:

```powershell
python -m venv .clrs_venv
.\.clrs_venv\Scripts\python.exe -m pip install dm-clrs
$env:TF_CPP_MIN_LOG_LEVEL = "2"
.\.clrs_venv\Scripts\python.exe .\scripts\export_clrs_bridges.py
.\run_clrs_bridges.ps1 -Resume
```

The experiment reports predictive F1/AP/AUROC as well as the AP/AUROC of the
spanning marginal itself against ground-truth bridge edges.

METR-LA traffic forecasting (12 five-minute observations to the next 12):

```powershell
.\run_metr_la.ps1 -Resume
```

This resumable benchmark compares temporal-only GRU, weighted GCN, GAT,
fixed effective resistance, and spanning-attention Versions A, C, and D. It
uses chronological 70/10/20 splits and reports masked MAE, RMSE, and MAPE at
15-, 30-, and 60-minute horizons.

Full multi-seed confirmation on METR-LA and PEMS-BAY:

```powershell
.\run_traffic_full.ps1
```

The full runner uses five METR-LA seeds and three PEMS-BAY seeds, resumes at
epoch granularity, saves the best model for every new run, and produces JSON
and CSV summaries with mean, sample standard deviation, and 95% confidence
intervals. Re-running the same command continues any interrupted model.

Quick controlled bottleneck benchmark:

```powershell
.\run_experiments.ps1 -Task synthetic -Runs 3 -Epochs 80
```

Dataset diagnostics:

```powershell
.\run_experiments.ps1 -Task diagnostics -Dataset "PROTEINS,ENZYMES,IMDB-BINARY,MUTAG"
```

Graph classification:

```powershell
.\run_experiments.ps1 -Task real -Dataset PROTEINS -Runs 10 -Epochs 300
```

Complete repeated study (long-running):

```powershell
.\run_full_study.ps1 -Runs 10 -Epochs 300 -SyntheticEpochs 200
```

## Phase 2: Versions C/D, expressivity, tuning, and rewiring

Run a short end-to-end validation first:

```powershell
.\run_phase2_smoke.ps1
```

Run the full phase-2 study (long-running):

```powershell
.\run_phase2.ps1 -Runs 10 -Epochs 250 -TuningTrials 12 -TuningRuns 3
```

If Windows restarts or a run is interrupted, issue the same command with
`-Resume`:

```powershell
.\run_phase2.ps1 -Runs 10 -Epochs 250 -TuningTrials 12 -TuningRuns 3 -Resume
```

Resume mode keeps completed C3 and synthetic studies, continues tuning after
the last saved tuning run, and continues final evaluation after the last saved
model run. JSON checkpoints are written atomically so an interruption cannot
replace the previous valid checkpoint with a partial file. Keep all numerical
arguments identical to the original command; the scripts reject incompatible
checkpoints.

The phase-2 runner performs, in order:

1. correctness tests;
2. the C3 cubic-graph expressivity experiment;
3. the harder noisy small-world bottleneck experiment;
4. an equal 12-trial, 3-split tuning budget for every model and dataset; and
5. final repeated evaluation on PROTEINS, ENZYMES, and IMDB-BINARY.

The new models are `st_c` (independent multi-head spanning distributions) and
`st_d` (one structural factorization reused by all later layers). Exact
component Laplacians of the same size are also grouped into batched Cholesky
calls. Every spanning layer logs conductance dispersion, marginal range and
entropy, and Spearman correlations with fixed effective resistance and an
inverse-degree heuristic in its result JSON.

The C3 task uses two 10-node, 3-regular graph classes with constant features:
the Petersen graph and a cubic graph containing a bridge. Standard 1-WL
message-passing models cannot distinguish them. Its mean+max readout is shared
by every compared model. Spanning marginals are used as unnormalized inclusion
probabilities; applying a neighbor softmax would erase their absolute mass on
constant features.

`diffwire`, `fosr`, and `sdrf` are unified-protocol adaptations of the core
algorithms from the official [DiffWire](https://github.com/AdrianArnaiz/DiffWire),
[FoSR](https://github.com/kedar2/FoSR), and
[SDRF](https://github.com/jctops/understanding-oversquashing) repositories.
FoSR and SDRF are deterministic cached preprocessing steps under
`data/rewired/`; these are not the projects' original end-to-end training
stacks, which keeps splits, features, optimizer budgets, and classifier code
controlled across methods.

Individual commands are also available:

```powershell
.\.venv\Scripts\python.exe scripts\run_c3_expressivity.py --device cuda
.\.venv\Scripts\python.exe scripts\run_synthetic.py --device cuda
.\.venv\Scripts\python.exe scripts\tune_hyperparameters.py --dataset PROTEINS --trials 12 --tuning-runs 3 --device cuda
.\.venv\Scripts\python.exe scripts\run_graph_classification.py --dataset PROTEINS --tuning-file results_v2\tuning\proteins_tuning.json --device cuda
```

CSL structural expressivity benchmark (official stratified five-fold protocol):

```powershell
.\.venv\Scripts\python.exe scripts\run_csl.py --device cuda --resume
```

CSL uses constant node features, three folds for training, one for validation,
and one for testing. It checkpoints every model/fold under `results_v2/csl/`.

The smoke suite takes roughly a minute on the local RTX 5060 Ti. A full study
can take many hours because every proposed-model layer performs exact float64
factorizations. Run `run_full_study.ps1` overnight and keep the machine awake.

Models are `gcn`, `gin`, `gat`, `diffwire`, `fosr`, `sdrf`, `degree_gate`,
`local_gate`, `fixed_er`, `fixed_feature`, `random_er`, `stopgrad`, `st_a`,
`st_b`, `st_c`, and `st_d`. Results are JSON files under `results/` or
`results_v2/`; dataset diagnostics are CSV.
Every run creates a new stratified 80/10/10 split, initializes a fresh model,
selects epochs using validation accuracy, and reports a 95% confidence interval.

The exact spanning calculation is cubic in nodes per connected component and runs in float64.
Start with batch size 16 or 32 for the proposed models. Baselines can use larger
batches. Peptides and large node-classification graphs require the proposed JL
approximation and are intentionally outside this exact implementation.
