# V19 preregistration: attribution controls and a published training recipe on ZINC-12k

Written 2026-12-19, before any V19 run. No earlier result files are changed.

## 0. Why

Review of the manuscript raised two points that only new training runs can settle.

1. **Confound.** V10 compared `rd` with `spd` on ZINC-12k (MAE 0.0880 against 0.1669). `rd` adds two inputs at
   once, pair resistances and the node feature L+_uu, and it contrasts a global feature with a local one. The
   pair-only and node-only ablations exist for counting (V11), Peptides-struct (V15) and ogbg-molhiv (V18), but
   **not for ZINC**. No control with other global pair features on the same pairs was ever run.
2. **Weak baselines.** Our GINE+RWSE on ZINC (0.1014, V12) is far from the published GINE+RWSE-20 (0.070 +/- 0.004,
   Rampasek et al. 2022, Table B.1). We used one untuned recipe.

ZINC-12k was chosen because it is where the claim under review was made. That is dataset-level selection and is
disclosed here. No other dataset is used in V19.

## 1. Data and features

ZINC-12k, official PyG splits (10,000 / 1,000 / 1,000), atom types (28) and bond types (1-3) kept. Pairs = all
ordered node pairs at shortest-path distance 1 or 2, exactly as in V10. Resistance features are those of V10
(exact, unit conductances). New in V19: powers of the symmetric normalised adjacency N = D^-1/2 A D^-1/2 for
t = 1..20, `walk_pair` = [N^t]_uv on the same pairs and `walk_node` = [N^t]_uu (the t-step return probability,
i.e. RWSE). All features use topology only. Unit tests check the features against a direct computation.

## 2. Stage A: attribution (V10 recipe)

Six models, all with the V10 ZINC architecture: two-hop pair GNN, GINE layers, width 128, six layers, sum readout.

| model | pair input besides bond + SPD | node input besides atom + degree |
|---|---|---|
| `spd` | none | none |
| `rd` | [R, 1/(1+R), log(1+R)] | [L+_uu, log(L+_uu + 1e-3)] |
| `rd_pair_only` | as `rd` | none |
| `rd_node_only` | none | as `rd` |
| `rw4` | [N^t]_uv, t = 1..4 | [N^t]_uu, t = 1..4 |
| `rw20` | [N^t]_uv, t = 1..20 | [N^t]_uu, t = 1..20 |

`spd` and `rd` are byte-for-byte the V10 models (parameter counts 323,585 and 327,041, checked by a unit test).
`rw4` and `rw20` replace each resistance input of `rd` by a linear map of the walk counts and have slightly more
parameters (reported). Training is the V10 recipe as run in V12: Adam lr 1e-3, batch 128, L1 loss, gradient-norm
clip 10, ReduceLROnPlateau (factor 0.5, patience 20, min lr 1e-5), at most 500 epochs, stop after 100 epochs
without validation improvement or 40 at the minimum learning rate. No dropout, no weight decay.

Seeds 72-81 (ten, fresh), seed-major order, identical data order within a seed.

**Primary family (Holm over four, exact two-sided paired signed-rank tests, alpha 0.05):**

- A1 `rd_pair_only` vs `spd`: do pair resistances alone lower the error?
- A2 `rd_node_only` vs `spd`: do node features alone lower the error?
- A3 `rd` vs `rd_pair_only`: do node features add to pair features?
- A4 `rd` vs `rw20`: does resistance differ from a 20-step walk encoding on the same pairs?

**Secondary family (Holm over four):** `rd` vs `spd` (replication of V10), `rw4` vs `spd`, `rw20` vs `spd`,
`rd` vs `rw4`.

**Interpretation fixed in advance.**

- The V10 gain is attributed to pair features if A1 is significant with lower error for `rd_pair_only` and its
  mean gain over `spd` is at least 80% of the gain of `rd` over `spd`. It is attributed to node features if the
  same holds for A2. Otherwise it is reported as joint.
- If A4 is not significant, we report that resistance and 20-step walk counts are not distinguished by this
  experiment, with the confidence interval of the difference. If `rw20` has significantly lower error than `rd`,
  we report that walk counts are the better encoding here. If `rd` has significantly lower error, we report that
  resistance carries information that 20-step walk counts on these pairs do not supply to this model.
- A non-significant test is reported as inconclusive, with its interval, never as equivalence.

## 3. Stage B: published training protocol

Three models, each at the largest width (multiple of four) with at most 500,000 parameters:

- `gine_rwse`: GINE on the bonds, ten layers, RWSE-20 node encoding (our implementation);
- `spd` and `rd`: the pair GNN of stage A, six layers.

Training follows the GraphGPS ZINC protocol: AdamW, lr 1e-3, weight decay 1e-5, batch 32, 2000 epochs, linear
warm-up over 50 epochs then cosine decay to zero (stepped per epoch), gradient-norm clip 1, L1 loss, no early
stopping. The test MAE is taken at the epoch with the lowest validation MAE. The architectures are ours; only
the training protocol is taken from the publication. This is a stronger recipe, not a hyperparameter search:
nothing is tuned on validation or test scores.

Seeds 72-77 (six), seed-major order. With six pairs the smallest exact two-sided p is 2/64 = 0.031.

**Primary:** `rd` vs `spd`. Does the contrast of V10 persist under the stronger recipe?
**Secondary (Holm over two):** `rd` vs `gine_rwse`, `spd` vs `gine_rwse`.
**Descriptive:** our `gine_rwse` against the published 0.070 +/- 0.004. If it stays above 0.080 we report that our
implementation does not reproduce the published baseline and restrict stage B to within-study statements.

## 4. Rules

- No test-based tuning, no seed or model exclusions. A fit that produces a non-finite loss is retried once from
  scratch; if it fails twice it is listed as failed and the affected comparisons are reported with the seeds
  that remain, flagged as incomplete.
- Tests are computed only when every model of a family has all its seeds. Interim summaries show means only.
- Stage A runs first. If time runs out, stage A stands on its own and stage B is reported with the seeds completed.
- Checkpoints are written atomically (every 10 epochs in stage A, every 5 in stage B) with optimiser, scheduler
  and all random states. Runs can be paused and resumed; a resumed run repeats at most the epochs since the last
  checkpoint.
- Smoke outputs (`results_v19/smoke`) are kept separate and never analysed.
- Not in V19: tuned baselines on Peptides-struct and ogbg-molhiv, and GRIT with shorter encodings. Those remain
  open and are stated as limitations.

## 5. Expected cost on one RTX 5060 Ti

Stage A: 60 fits of at most 500 epochs at about 1.3-1.5 s per epoch, about 12 hours at most.
Stage B: 18 fits of 2000 epochs. The time per epoch at batch 32 is not known in advance; we expect 2-4 hours per
fit, 36-72 hours in total. `driver_status.json` reports seconds per epoch once training starts.
