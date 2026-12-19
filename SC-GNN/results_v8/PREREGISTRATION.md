# V8 preregistration: real-data pre-screen and `st_a_stable` vs the MPNN family

Written 2026-11-25, **before any V8 run**. Earlier result directories are unchanged.
Motivation: V7 showed `st_a_stable` (A-ST with zero-init, log-domain conductance, float64 structure, 10x conductance-MLP lr) is the first variant that reliably learns the cycle-task barrier (30/30 seeds at n = 64/96/128; all controls at chance). It has never been run on real data (V3-V6 used the unstabilised A-ST/D-ST). V7 also showed the method is far behind GraphGPS on real benchmarks so far, so the success criterion below was chosen by the project owner as **"beats the message-passing family"**, with GraphGPS reported but not required.

## 1. Datasets (fixed now, not changed after any result)

| name | source | task | metric (lower is better) | split |
|---|---|---|---|---|
| `zinc` | PyG `ZINC(subset=True)` (ZINC-12k) | graph regression, 1 target | MAE | official |
| `peptides_struct` | PyG `LRGBDataset('Peptides-struct')` | graph regression, 11 targets | MAE | official |
| `nci1` | PyG `TUDataset('NCI1')` | graph classification, 2 classes | error rate (1 - accuracy) | per-seed random 80/10/10, identical across models within a seed |

Integer node features are one-hot encoded; edge attributes are not used by any model (a uniform handicap for all models, GraphGPS included). A dataset that cannot be downloaded or loaded is recorded as such and skipped; it is never replaced by another dataset after the fact.

## 2. Stage A: validation-only pre-screen

Question: does adding **fixed effective-resistance information** to a local gate help on this dataset? This is a cheap heuristic for "global structure carries label signal here"; it is not a claim about `st_a_stable`.
Models: `local_gate`, `fixed_feature` (local gate that also sees the fixed-ER edge marginal), `fixed_er` (message weights = fixed-ER marginals).
Protocol: hidden 64, 4 layers, dropout 0.1, AdamW lr 1e-3, wd 1e-4, batch 64, max 30 epochs, patience 10, seeds 42-44, **on the first 2000 training graphs and first 1000 validation graphs only** (exact structure models are expensive: every distinct graph size in a batch needs its own factorisation). **Only validation numbers are computed; the test split is never evaluated in this stage.**
Per seed take the best validation score. `gain = (mean_val(local_gate) - mean_val(best of fixed_feature, fixed_er)) / mean_val(local_gate)`, where the "best" is decided on mean validation score.
**Selection rule:** a dataset is selected iff `gain >= 3%` and the better resistance model beats `local_gate` in >= 2 of the 3 seeds. If more than two qualify, keep the two with the largest gain. If none qualifies, Stage B is not run and the outcome is reported as "no resistance signal on any candidate" (a negative result).

**Feasibility gate (cost only, fixed now).** After selection, the driver extrapolates the Stage B cost for 10 seeds from the measured Stage A `fixed_er` epoch time (x dataset-size ratio x 3.4 for the three structure models x 50 epochs). A selected dataset whose forecast exceeds **40 h** is skipped and reported as infeasible in `results_v8/infeasible.json`; it is not replaced by another dataset.

## 3. Stage B: full comparison on the selected datasets

Models: **`st_a_stable`** (the method), MPNN family `gcn`, `gin`, `gat`, `local_gate`, `fixed_er`, `stopgrad`, and the reference `gps` (GCN local branch + global attention, RWSE-8).
Protocol: hidden 64, 4 layers, dropout 0.1, AdamW lr 1e-3, wd 1e-4 (conductance MLP of `st_a_stable` at 10x lr), batch 64, grad-clip 5, max 100 epochs, patience 20, early stopping on validation loss (L1 for regression, cross-entropy for classification), test metric at the best validation epoch, seeds 42-51, no hyperparameter search, same data order within a seed. `st_a_stable` computes the Cholesky in float64; the others use their default dtype. Seed-major order; a time budget stops only between complete seeds.

## 4. Decision rule

For each selected dataset: **`st_a_stable` wins** iff its mean test score is lower than that of every MPNN-family model and each of the six paired comparisons has exact two-sided Wilcoxon p < 0.05 after Holm correction (10 seeds; smallest attainable p is 0.00195, so Holm over 6 is attainable).
**Overall win:** `st_a_stable` wins on at least one selected dataset. Additionally reported (not required): comparison with `gps`, per-epoch cost, and the sizes of all effects. Everything is reported whether or not it wins: all candidate datasets with their pre-screen outcome, all models, all seeds, all failures.

## 5. Known risks stated in advance

- `st_a_stable` is expected to be several times slower per epoch than the MPNNs and much slower than GraphGPS; cost is reported next to accuracy.
- GraphGPS has beaten every spanning variant on all earlier real benchmarks; a win over the MPNN family may not survive against GraphGPS, and that would be reported plainly.
- The pre-screen is a heuristic: a dataset can pass it and still not benefit from `st_a_stable`, or fail it and benefit. The selection rule is fixed anyway to avoid choosing datasets by test results.
- 3 seeds make the pre-screen noisy; the 3%/2-of-3 thresholds were set before seeing any number.


*Amendment (2026-11-25, before any V8 run): Stage A subset sizes and the Stage B feasibility gate were added after a cost estimate showed the original Stage A could take ~10 h on Peptides-struct and Stage B several days. No result had been produced.*
