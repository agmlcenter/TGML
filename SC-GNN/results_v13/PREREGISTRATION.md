# V13 preregistration: effective resistance inside GRIT on ZINC-12k

Written 2026-12-02, **before any V13 run**. No earlier result files are changed.

## 0. Question

V10 and V12 showed that resistance pair features beat equal-cost message passing on ZINC: test MAE 0.088, replicated at 0.0876. They remain below the published state of the art; GRIT reports 0.059 ± 0.002 (Ma et al., ICML 2023).

V13 asks two things:
1. **Primary:** does adding effective resistance to GRIT, the strongest published ZINC model we can reproduce, improve it?
2. **Secondary:** do learned conductances help further?

ZINC was chosen using our earlier ZINC results. That is dataset-level selection; it is disclosed here, and no other dataset is tried in V13.

## 1. Models (`src/scgnn/grit_port.py`)

**The port.** A dependency-free port of the official GRIT code at commit `6c988ea600a606fbb49a2246c64a2d37396b3ab5`, using its ZINC config `configs/GRIT/zinc-GRIT-RRWP.yaml`:
- 10 layers, hidden 64, 8 heads, full attention, attention dropout 0.2, no other dropout;
- RRWP with 21 steps, signed-sqrt edge gating, clamp 5, degree scaler;
- BatchNorm (momentum 0.1), edge updates, sum pooling, SAN head 64-32-16-8-1;
- atom and bond embeddings.

The only intended difference is that the atom embedding has 28 rows instead of 21 (448 unused parameters; ZINC-12k uses types 0-20). Unit tests check the RRWP values and orientation, the all-pairs layout and the softmax against reference implementations.

**The three models.**
- **`grit`:** the reproduction.
- **`grit_rd`:** GRIT plus resistance inputs. Each pair input gets [R, 1/(1+R), log(1+R)] from unit-conductance effective resistance; for bonds, this R is the spanning edge centrality. Each node input gets [L⁺ᵢᵢ, log(L⁺ᵢᵢ + 1e-3)]. This adds 320 parameters (474,369 vs 474,049).
- **`grit_rdl`:** `grit_rd` plus learned conductances. Every layer adds W_l·(feat(R_l) − feat(R_fixed)) to the pair state. R_l comes from conductances exp(8·tanh(MLP(h_i+h_j, |h_i−h_j|)/8)) on bonds, with a zero-initialised MLP of hidden size 16. The model therefore starts exactly at `grit_rd` (unit-tested). Gradients flow through the float64 Cholesky, and the conductance parameters use a 10× learning rate. It has 497,099 parameters.

All three models are under the conventional 500k budget for ZINC.

## 2. Training (`scripts/run_v13.py`): GRIT's published recipe, unchanged

- **Data:** PyG ZINC `subset=True` with the official splits.
- **Optimiser and loss:** batch 32, L1 loss, AdamW with lr 1e-3 and weight decay 1e-5, gradient clipping at norm 1.0.
- **Schedule:** 2000 epochs; linear warm-up over 50 epochs, then cosine decay to 0, stepped per epoch (as in GRIT's scheduler).
- **Model selection:** the test MAE reported is at the epoch with the lowest validation MAE (GRIT's `metric_best: mae`, `argmin`).
- **No tuning:** no hyperparameter search for any model.
- **Checkpoints:** every epoch, atomically, including the optimiser, scheduler and RNG states. A resumed run matches an uninterrupted one up to floating-point noise.

## 3. Seeds, order and budget (`scripts/run_v13_all.py`)

- **Seeds and pairing:** seeds 0-5, paired across models (same seed, same data order).
- **Concurrency:** two runs share the GPU.
- **Order:**
  1. `grit` and `grit_rd` on seed 0;
  2. the **kill gate**;
  3. seeds 1-3 of both;
  4. `grit_rdl` on seeds 0-3;
  5. seeds 4-5 of `grit`/`grit_rd`;
  6. seeds 4-5 of `grit_rdl`.
- **Budget:** 144 h of wall-clock time from the first launch. Runs that are unfinished at the deadline are listed and never analysed.

**Kill gate.** If `grit` seed 0 reaches a test MAE above 0.067, the port does not reproduce GRIT and no further runs start. That threshold is the published 0.059 plus 4 published standard deviations. The seed-0 `grit_rd` result is still reported.

## 4. Decision rules (`scripts/summarize_v13.py`)

**Primary: "resistance improves GRIT".** This needs all three of the following:
- at least 4 paired seeds;
- a lower mean test MAE for `grit_rd` than for `grit`;
- a two-sided paired t-test with p < 0.05.

The exact Wilcoxon p-value is also reported. With n ≤ 6 its smallest possible value is 0.031, so it serves as a consistency check and not as the gate.

**Secondary (reported, with no correction claimed):** `grit_rdl` vs `grit_rd`, and `grit_rdl` vs `grit`, with the same statistics.

**Descriptive only:** whether the mean of `grit_rd` is below the published GRIT value of 0.059. Any state-of-the-art wording also requires checking results published after GRIT. A small paired gain over our own `grit` is reported as exactly that.

Everything is reported regardless of the outcome.

## 5. Risks

- **The port may fall short of 0.059.** The kill gate catches this after about one run.
- **Parallel runs.** Two processes on one GPU change the timing, not the results.
- **Runtime.** The full schedule takes days. The block order guarantees at least 4 seeds of every model before seeds 4-5 start.
