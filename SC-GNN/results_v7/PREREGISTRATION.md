# V7 preregistration: Gate-1 stabilisers + ECHO-Synth pilot

Written 2026-11-23, **before any V7 training run**. Earlier result directories are unchanged.
Test numbers are not used for any choice below; every choice is fixed here or selected on validation loss.

## 1. What changed in the model (V7 Gate 1, "stabilise D-ST")

New model names `st_d_stable`, `st_a_stable` (code: `SpanningTreeConv(log_domain=True, zero_init=True)`):

1. **Zero-initialised conductance head.** Last layer of the conductance MLP starts at 0, so training starts from uniform conductance (Fixed-ER) and the gradient through R_eff is informative from step 1.
2. **Log-domain conductance** `w = exp(C*tanh(logit/C))`, C = 8 (smooth bound, no dead zone). Rationale: the spanning measure depends only on log-conductance ratios, and d(log w)/d(logit) ~ 1 across the range, whereas softplus decays like 1/logit once an edge is "on".
3. **Separate learning rate** for the conductance MLP: 10x the base rate (1e-2) for the `*_stable` models only. This is a deviation from the "single lr 1e-3" protocol and is the only one; all other models use 1e-3.

Not implemented: curriculum (needs a task-specific schedule); temperature is fixed at 1. Unit tests: `tests/test_v7_stable.py` (37 tests pass in total).
These stabilisers are **not yet validated on the cycle task** (V7 Gate 1 target: >= 8/10 seeds > 95% at n = 64, 96, 128). That check is a separate pending run; this pilot does not claim Gate 1.

## 2. Dataset

ECHO-Synth (ICLR 2026; MIT licence; Hugging Face `lucamiglior/echo-benchmark`). Official 5760/2160/2160 split, 6 topologies x 24 diameters. Files loaded through an allow-listed unpickler (`src/scgnn/echo.py`).
**Primary task: `diam`** (graph-level regression, target = diameter/40, loss = log10 MSE as in ECHO, metric = test MAE in hops). **Secondary, exploratory: `sssp`** (node-level), only if time remains after `diam`.

Selection rationale (made before seeing any result): `diam` is graph-level and the quickest; ECHO-Chem is infeasible (>170k graphs, exact FP64 Cholesky).

**Known structural risk, stated in advance.** I measured the validation split: all graphs are connected, and **50% are trees** (cyclomatic number 0). On a tree every edge is a bridge, so every spanning marginal is exactly 1 and the spanning layer carries no structural signal there; only ladder / grid / residual-edge graphs can benefit. The tasks are distance-based and node features are noise (random scalar + source flag), so the benchmark is not built around the connectivity mechanism of the cycle task. **Prior expectation: no spanning variant beats the best baseline.** A win would be a surprise.

## 3. Protocol

Hidden 64, 8 layers (ECHO reference depth), dropout 0.1, AdamW lr 1e-3, weight decay 1e-4, batch 64, grad-clip 5, **max 100 epochs, patience 20** (compute-limited; ECHO uses 1000/50), validation early stopping on log10-MSE, readout add+mean+max, no hyperparameter search. Test metric taken at the best-validation epoch. Seeds 42-46 (pilot). Exact paired two-sided Wilcoxon; with 5 seeds the smallest possible p is 0.0625, so **the pilot is descriptive and cannot establish significance**.

Models (9): GCN, local gate, Fixed-ER, stop-gradient, D-ST, A-ST, D-ST-stable, A-ST-stable, GraphGPS (RWSE-8, GCN local branch).
Dropped from the pilot for time (not for results): GIN, degree gate.

## 4. Hypotheses and decision rules

- **H1 (stabiliser helps D-ST):** `st_d_stable` test MAE < `st_d` test MAE, mean over seeds and in >= 4/5 seeds.
- **H2 (gradient through R_eff matters, replicated):** `st_a` or `st_a_stable` mean MAE < `stopgrad` mean MAE.
- **H3 (any win over strong baselines):** the best spanning variant (chosen by **mean validation loss**, not test) has mean test MAE lower than both `local_gate` and `gps`, with a margin >= 3% and lower in >= 4/5 seeds.
- **Extension rule:** only if H3 holds are seeds 47-51 run (to reach 10) and p-values reported. If H3 fails, the result is reported as a negative result for ECHO-Synth `diam`; no other dataset or task variant is substituted.

Published ECHO numbers (GRIT 1.014, A-DGN 1.151, GPS 2.160 MAE) are quoted as context only; they come from a different protocol (tuned hyperparameters, 1000 epochs) and are not compared in any test.

## 5. Reporting

All 9 models x all completed seeds are reported, including divergences. Any deviation goes to `results_v7/deviations.md`. If the Kaggle time limit is hit, stop only between complete seeds and record unrun seeds.

---

# Addendum A (2026-11-23, before any Gate-1 run): cycle-task validation of the stabilisers

This is the actual V7 Gate 1 test, and the primary evidence for "the fixes improve the method". The ECHO pilot above is secondary.

**Task / protocol.** V5 cycle task (provable barrier), n = 64, then 96, then 128. Unchanged V5 protocol: 3000 graphs (2000/500/500), hidden 64, 4 layers, dropout 0.1, AdamW 1e-3, batch 50, <= 120 epochs, patience 20, seeds 0-9, 3 restarts (best by validation loss), success = test accuracy > 95%. The only change is the conductance-MLP learning rate of the `*_stable` models (10x).
**Models:** `st_d` (V5 reference), `st_d_stable`, `st_a_stable`, `st_r_stable`, `local_gate`, `fixed_er`, `stopgrad`. (V5 numbers for `st_a`: 10/10, 10/10, 8/10 at n = 24/40/64; `st_d`: 10/10, 2/10, 0/10.)
**Order:** seed-major per n; a time budget stops only between complete seeds and any unrun seed is logged in `deviations.md`. n = 96 and 128 start only after n = 64 finishes.

**Hypotheses (decision rule fixed now).**
- **G1 (fix works):** `st_d_stable` succeeds in >= 8/10 seeds at n = 64, and its mean accuracy exceeds `st_d`'s with exact paired Wilcoxon p < 0.05 (Holm over the stable-vs-reference comparisons).
- **G2 (scales):** same >= 8/10 criterion at n = 96 and n = 128.
- **G3 (specificity):** `st_d_stable` beats `fixed_er`, `stopgrad` and `local_gate` (Holm p < 0.05) at every n where G1/G2 hold.
- **Gate verdict:** Gate 1 passes only if G1, G2 and G3 all hold. If G1 fails, the stabilisers are reported as not fixing D-ST (a negative result) and no further tuning is done on the same seeds.

`st_r_stable` and `st_a_stable` are exploratory (no pass/fail role).

---

# Addendum B (2026-11-23, still before any V7 result exists): numerics

Found while debugging the first Gate-1 launch (it crashed at start, producing no results):

1. **The V5-era cycle models ran their Cholesky in float32.** `SpanningTreeConv` passes `compute_dtype = weight.dtype` (float32); float64 is used only as a retry if float32 raises. Float64 was explicit only in the OPF scaling runs (`fp64_spanning`). `PROJECT_SUMMARY.md` ("exact FP64 Cholesky is required") therefore overstates what the cycle experiments did. Reference numbers for `st_d` / `st_a` / `fixed_er` / `stopgrad` in this study are float32-with-fallback, as in V5.
2. **The `*_stable` models now compute the Cholesky in float64.** Log-domain conductances span e^+-8, so condition numbers reach ~1e7, beyond float32 resolution; a silent loss of accuracy would confound the test. Consequence: `st_d_stable` vs `st_d` differs in **three** stabilisers plus dtype; Gate 1 evaluates the package, not each component.
3. **Kaggle crash:** `torch.cholesky_inverse` (batched MAGMA `potrs`) raised "illegal memory access" on Kaggle's torch 2.11 + CUDA 13 image (Tesla T4). With `SCGNN_SAFE_INVERSE=1` the inverse is computed from two triangular solves instead (identical to rounding; unit-tested incl. gradients). The default code path is unchanged.

Decision rules G1-G3 are unchanged.

---

# Addendum C (2026-11-23, before any V7 result exists): execution

Kaggle was abandoned (retired P100, T4 float64 at ~1/32 rate, a CUDA 13 batched-MAGMA crash, 45+ min queues). Everything runs locally on an RTX 5060 Ti through `scripts/run_v7_all.py`, which (i) runs a GPU preflight that smoke-tests every model of both pipelines and fails before any long run if something is broken, (ii) runs the stages `gate64`, `echo`, `gate96`, `gate128` in that order, and (iii) writes `results_v7/SUMMARY.md` with `scripts/summarize_v7.py`, which applies the decision rules of this document mechanically. The preflight found and fixed one bug before launch (single-epoch timing `None`). Per-model failures are recorded under `failures` in the result JSON, never silently dropped. Time budgets (default 8 h per n, 10 h for ECHO) stop only between complete seeds; unrun seeds must be listed in `deviations.md`. Hardware is recorded in `results_v7/environment.json`. The reference models (`st_d`, `fixed_er`, `stopgrad`, `local_gate`) use float32 structure; `*_stable` use float64. Decision rules G1-G3 and H1-H3 are unchanged.
