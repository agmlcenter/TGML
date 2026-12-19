# V9 preregistration: learned effective-resistance attention bias for a graph transformer

Written 2026-11-26, **before any V9 run**. Earlier result directories are unchanged.

## 0. Why this model

V3-V8: spanning centrality used as the *message weight* never beat a learned local gate or GraphGPS on real data. V9 changes the role: spanning/resistance information is **added** to the strongest baseline (a GPS-style transformer) as an attention bias instead of replacing local message passing.
The same inverse of (L + J/|c|) that yields edge marginals also yields **all-pairs effective resistance** R_ij = G_ii + G_jj - 2 G_ij. A fixed (unit-conductance) resistance bias is prior art (resistance-distance encodings: Zhang et al., ICLR 2023 / Graphormer-GD; Velingker et al., affinity-aware GNNs). The V9 hypothesis is that **learning the conductances** (gradient through R_eff, as in `st_a_stable`) improves on the fixed bias. The V5/V7 cycle task motivates it: unit-conductance resistance (Fixed-ER) stayed at chance there while learned conductances reached 100%. **A thorough prior-art search for learned-conductance resistance biases has not been done yet**; it is required before any paper claim.

## 1. Models (`src/scgnn/resistance_transformer.py`, `scripts/run_real_v9.py`)

All three main variants share one architecture: RWSE-8 input, 4 GPS-style layers (GCN local branch + 4-head global attention + FFN, batch norm), hidden 64, dropout 0.1, readout mean+max+sum, 2-layer head.
- `rdgps_none`: no attention bias (plain GPS-style transformer).
- `rdgps_fixed`: bias = per-layer linear map of [log(1+R), log(1+R)^2, 1/(1+R), different-component flag] to the 4 heads with unit conductances (R computed once per graph, no gradient).
- `rdgps_learned`: each layer learns conductances w_e = exp(8 tanh(MLP(h_i+h_j, |h_i-h_j|)/8)) from its input features; gradient flows through the float64 Cholesky to the conductances. The conductance head is zero-initialised, so it **starts exactly at `rdgps_fixed`**; its parameters use a 10x learning rate (the V7 stable recipe).
- References in Stage B only: `gps_pyg` (PyG GPSConv, as in V8), `gin`, `local_gate` (the strongest V8 MPNN on NCI1).
Unit tests (`tests/test_v9.py`): exact agreement with networkx resistance distance (weighted, disconnected), invariance to batch partners/padding, learned == fixed at initialisation, gradient reaches the conductance heads.

## 2. Datasets

`zinc` (ZINC-12k, MAE), `peptides_struct` (MAE, 11 targets), `nci1` (error rate; per-seed 80/10/10 split). Same loaders and one-hot encoding as V8; edge attributes unused by every model. ZINC failed in V8 because a crash during download left a corrupt archive; the V9 loader deletes a corrupt ZINC download and retries once. If a dataset still cannot be loaded it is skipped and recorded, never replaced.

## 3. Stage A: validation-only kill test

Models `rdgps_none`, `rdgps_fixed`, `rdgps_learned`; first 2000 train / 1000 val graphs; seeds 42-44; AdamW lr 1e-3, wd 1e-4, batch 64, max 30 epochs, patience 10. **Test split never evaluated.**
Per dataset: `gain_fixed = (val(fixed) - val(learned)) / val(fixed)`, `gain_none = (val(none) - val(learned)) / val(none)` (means over seeds).
**A dataset passes iff gain_fixed >= 2% and gain_none >= 2%, and `learned` beats each of the two in >= 2 of 3 seeds.** At most two datasets go to Stage B (largest gain_fixed). If none passes, V9 stops with the result "learned resistance bias does not beat the fixed bias" (negative result).
**Feasibility gate:** Stage B cost for 10 seeds is extrapolated from Stage A timings (learned + fixed + none + references, dataset-size ratio, 50 epochs); a dataset forecast above 40 h is skipped and recorded in `infeasible.json`.

## 4. Stage B: full comparison and decision rule

Models `rdgps_none`, `rdgps_fixed`, `rdgps_learned`, `gps_pyg`, `gin`, `local_gate`; full data; seeds 42-51; max 100 epochs, patience 20; test metric at the best-validation epoch; same data order for every model within a seed.
**Win:** on at least one Stage-B dataset, `rdgps_learned` has lower mean test score than **both** `rdgps_fixed` and `rdgps_none`, each with exact paired two-sided Wilcoxon p < 0.05 after Holm correction over these two comparisons (10 paired seeds required). Comparisons with `gps_pyg`, `gin`, `local_gate` and per-epoch cost are reported, not required. Everything is reported regardless of outcome.

## 5. Known risks

- The fixed resistance bias may already capture what helps; learned may add nothing (this is exactly what Stage A tests).
- Dense padding makes each factorisation O(B * N_max^3) in float64; `rdgps_learned` does one per layer, so it is the slowest model by a wide margin (cost is reported).
- Without edge features all models are below published ZINC/Peptides numbers; only the relative comparison within V9 is claimed.
