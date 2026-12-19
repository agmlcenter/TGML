# V10 preregistration: effective-resistance pair features on published counting benchmarks

Written 2026-11-27, **before any confirmatory V10 run** (seeds 42-51). Earlier result directories are unchanged.

## 0. Why

V3-V9 used spanning centrality on real-world benchmarks (OPF, PowerGraph, NCI1, Peptides, ZINC without bonds, ECHO) and never beat strong local baselines.
V10 moves to an **established benchmark with published baselines**: the node-level substructure-counting benchmark of Huang et al. (I2-GNN, ICLR 2023; also used by DR-FWL, NeurIPS 2023).
It is synthetic but standard, and it targets exactly what spanning centrality encodes: an edge's effective resistance R_e (its spanning edge centrality under unit weights) depends on the cycles through it (an edge of an isolated k-cycle has R = (k-1)/k; a bridge has R = 1).

## 1. Exploratory pilot (disclosed; not part of the confirmatory analysis)

On 2026-11-27, on a Mac CPU: seeds 0-1, 150 epochs, the published split, with test errors printed. Normalized test MAE (mean of 2 seeds):

| task | mpnn | spd | rd |
|---|---|---|---|
| 3-cycle | 0.279 | 0.171 | 0.084 |
| 4-cycle | 0.226 | 0.186 | 0.132 |
| 5-cycle | 0.197 | 0.148 | 0.125 |
| 6-cycle | 0.147 | 0.111 | 0.101 |
| chordal cycle | 0.258 | 0.198 | 0.158 |

- **3 hops vs 2 hops.** An earlier pilot found 3 hops worse than 2. Its distances came from a buggy scipy Floyd-Warshall path (fixed; see §2), so `hops = 2` is fixed here and is not tuned further.
- **Learned conductances.** A learned-conductance prototype was worse than fixed resistance on 4-cycles (0.162 vs 0.138), so `rd_learned` is exploratory only.
- **Selection bias.** The pilot used the same fixed test split as the confirmatory run, so the choice of this benchmark is not blind to its test set. The confirmatory evidence is the 10 new seeds under the full schedule.

## 2. Data

- **Counting benchmark.** The exact `data.mat` files from the I2-GNN repository, pinned to commit `f514487625b42406dcd85ca55ac66436606f9aac` and SHA-256 checked:
  - `count_cycle` holds the targets 3-, 4-, 5- and 6-cycles;
  - `count_graphlet` holds tailed triangle, chordal cycle, 4-clique, 4-path and triangle-rectangle.
- **Splits and metric.** 5000 graphs, with the fixed published split of 1500 train, 1000 val and 2500 test. The metric is MAE / std, with std taken over train+val node labels exactly as in I2-GNN.
- **Label checks.** The unit tests verify the labels: the 3-, 4- and 5-cycle counts are recomputed with networkx on 40 graphs.
- **ZINC-12k.** The PyG `subset=True` version, with atom and bond types, scored by test MAE.
- **Preprocessing.**
  - Shortest-path distances come from Dijkstra on CSR (checked against networkx). scipy 1.18's dense Floyd-Warshall path silently returns wrong distances.
  - Resistance is the exact per-component pseudo-inverse (checked against networkx).

## 3. Models (`src/scgnn/pair_resistance.py`)

All four models share one architecture:
- degree embedding (+ atom embedding for ZINC);
- GINE layers with residual connections and BatchNorm;
- a jumping-knowledge node head (counting) or a sum-pool graph head (ZINC);
- 5 layers and hidden 64 (counting); 6 layers and hidden 128 (ZINC).

| model | messages | message attribute |
|---|---|---|
| `mpnn` | original edges | bond type; MPNN-family control |
| `spd` | all pairs with shortest-path distance <= 2 | distance embedding + bond type; control |
| `rd` | the same pairs | `spd`'s attribute + a per-layer linear map of [R, 1/(1+R), log(1+R)], plus the node feature L^+_ii |
| `rd_learned` | the same pairs | as `rd`, but every layer recomputes R from conductances learned from its input features |

- **`spd` vs `rd`.** The two have the same pairs and the same cost. `rd` has 4·layers·hidden + 3·hidden extra parameters; this is unit-tested.
- **`rd_learned`.** The conductances are zero-initialised, so the model equals `rd` at initialisation (unit-tested). It uses a float64 Cholesky and a 10× learning rate on the conductance parameters. It is exploratory.

## 4. Training (`scripts/run_v10.py`)

The settings follow I2-GNN (L1 loss on normalised targets, Adam lr 1e-3, ReduceLROnPlateau).

| setting | counting | ZINC |
|---|---|---|
| batch size | 256 | 128 |
| plateau factor / patience | 0.9 / 10 | 0.5 / 20 |
| max epochs | 1000 | 500 |
| early stop (epochs without val improvement) | 150 | 100 |

- Runs also stop once the learning rate has reached its minimum of 1e-5.
- The test score is taken at the best-validation epoch.
- Seeds are 42-51, with the same data order for every model within a seed.

## 5. Decision rule

**Task won.** A task is won when `rd` has a lower mean test error than **both** `mpnn` and `spd`, each by an exact paired two-sided Wilcoxon test with p < 0.05 after Holm correction within the family, using 10 paired seeds.

**Families.**
- **Primary family (decides V10):** cycle3, cycle4, cycle5 and cycle6. These are the hypothesis-driven tasks. Holm runs over their 8 comparisons. **V10 is a win if at least one primary task is won.**
- **Secondary family (reported, not decisive):** tailed_triangle, chordal_cycle, clique4, path4, triangle_rectangle and zinc, with Holm over 12 comparisons.
- **Exploratory:** `rd_learned` vs `rd` on every task, with Holm over 10.

**Published numbers.** The published normalised MAEs (MPNN, ID-GNN, NGNN, GNN-AK+, PPGN, I2-GNN, 2-DRFWL(2)) are printed beside ours for context and are never tested. **Expected honestly:** `rd` should beat the published MPNN row by a wide margin and remain about 10-100x worse than subgraph GNNs and 2-FWL-type models. Those models cost far more (O(n·m) or O(n³)); `rd` costs about the same as message passing over 2-hop pairs plus a one-off O(n³) preprocessing on graphs of at most 30 nodes.

Everything is reported regardless of outcome. A run that fails is recorded and excluded, never re-run with changed settings.

## 6. Prior art (to be expanded before any paper claim)

- **Resistance distance as a structural encoding is known.** Examples are Graphormer-GD / GD-WL (Zhang et al., ICLR 2023) and Velingker et al. (affinity-aware GNNs). V10's claim is narrow: at equal pairs and equal cost, resistance features count cycles better than shortest-path features on this published benchmark.
- **Not yet searched.** No search has been done yet for resistance features specifically on the I2-GNN counting benchmark.
