# V12: cached resistance with local adaptation on ZINC-12k

Frozen before any V12 training, 2026-11-30. No earlier results changed.

## Motivation and scope
V10 fixed RD achieved ZINC test MAE 0.0880 (10 seeds), versus 0.1669
for the same two-hop shortest-path architecture and 0.1830 for GINE.
V11 suggests local adaptation of cached global features is more promising
than per-layer learned dense factorization. This is a changed method, not
proof that the original ST attention wins. ZINC has been examined before;
fresh seeds measure optimization variability, not independent data replication.

Use only ZINC-12k here. No dataset shopping, no selective seed removal.
The target is the benchmark's computed molecular property, not a new
experimentally measured endpoint. No claim of state of the art from beating
our own controls. Additional real datasets require a separate follow-up.

## Models, parameters and inputs
Five models, all six layers and strictly <=500,000 parameters. Width is the
largest multiple of four within this budget, selected by parameter count only.
1. rd_local: V11 hybrid; two-hop pairs, fixed exact resistance and node L+
   diagonal, endpoint MLP rescaling R independently at each layer.
2. spd_local: exactly the same model/count, but pair features derive from SPD
   and node features from inverse degree/log(1+degree). No resistance input.
3. rd: fixed resistance, without learned pair rescaling, increased width to
   use the same budget. This controls extra capacity rather than holding width.
4. gine_rwse: original-edge GINE with topology-only RWSE-20.
5. gps_rwse: PyG GPSConv, GINE local branch, four attention heads, RWSE-20.
GINE/GPS are our implementations with a common training protocol, not exact
reproductions of published optimized scores. No claim that weak performance
of these implementations refutes published GraphGPS results.
All models preserve atom categories (28), bond categories (1--3; 0 means
nonedge), degree embedding, original edge features, and official splits.
RWSE and resistance use graph topology only. Unit conductances, no target
information. Cached preprocessing time and fingerprints recorded separately.

## Training and selection
Seeds 62--71 (ten). Adam, lr 0.001; conductance/pair-correction MLP lr 0.01
as in V10/V11, same for both learned hybrids. Batch128, 500 epochs maximum,
ReduceLROnPlateau factor .5/patience20/min lr1e-5, early-stop patience100
or 40 unimproved epochs at min lr. No dropout, clip norm10, L1 loss.
Same data/shuffle generator within each seed; validation chooses best epoch.
Evaluate test only once after completion. No hyperparameter search.
Atomic checkpoints include optimizer, scheduler, best model, and all RNGs.
Save per-seed MAE, validation, best epoch, train/validation histories, total
runtime, synchronized train seconds/epoch (exclude first), memory, params.

## Decisions and statistics
Primary: rd_local vs spd_local and rd (two paired exact two-sided signed-rank
permutation tests; Holm correction). Claim benefit only with 10 paired seeds,
lower mean MAE, and corrected p<.05 against BOTH controls.
Secondary: rd_local vs gine_rwse and gps_rwse (separate Holm family of two).
Report every result, 95% t intervals and every seed; no post-hoc model changes.
Historical context: GPS 0.070±0.004 and GRIT 0.059±0.002, reported mean±SD
in GRIT Table 1, not paired tests or guaranteed contemporary best results:
https://proceedings.mlr.press/v202/ma23c/ma23c.pdf
PyG control reference:
https://github.com/pyg-team/pytorch_geometric/blob/master/examples/graph_gps.py
Matching a published number is not sufficient for a novelty claim.

## Budget
One GPU worker, seed-major order across all five models to give comparable
coverage if time runs short. 23-hour wall-clock training deadline; test and
summary have remaining shutdown allowance within one day. Deadline checks
each epoch and an independent process watchdog. Missing runs are listed;
unfinished checkpoints are not included as completed test results. Time
limits may prevent all 50 fits. Full datasets are cached on disk, validation
batches cached on GPU; training retains shuffled graph-level batches128.
Smoke outputs are kept separate and never included in evaluation.
