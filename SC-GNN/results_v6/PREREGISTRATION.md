# V6 fast follow-up preregistration

Created before any V6 training run. The total execution budget is 48 wall-clock hours on the local RTX 5060 Ti. Earlier result directories remain unchanged.

## Scope and fixed protocol

V6 includes only the first four follow-ups that can be implemented and executed inside the two-day budget:

1. Case118 nested-subset audit at 1%, 5%, and 20% training data.
2. Independent low-data replication on PowerGraph IEEE24 binary cascading-failure classification.
3. Cycle-task optimization diagnostics at n=40 and n=64.
4. Periodic-refresh spanning attention (R-ST), with structural recomputation at layers 1 and L/2+1 and reuse between refreshes.

Sparse/approximate factorization research and broad hyperparameter grids are deferred because they cannot be validated within 48 hours. AdamW, learning rate 1e-3, dropout 0.1, weight decay 1e-4, validation early stopping, and identical paired subsets remain fixed. No test-set selection is permitted.

## H1: low-data audit

For each Case118 seed 42--51, one seeded permutation defines nested 1%, 5%, and 20% subsets. Models are Local-8, Physical-ER-feature-8, GraphGPS-8, D-ST-8, and R-ST-8. Two budgets are reported:

- epoch-matched: 60 epochs, patience 12;
- step-matched: at most 180 optimizer steps for every fraction, validation every three steps, patience 12 validations.

The V5 low-data result is considered robust only if D-ST beats Local-8 at both 1% and 5% under both budgets with exact paired p<0.05, and the 5% mean is not worse than the 1% mean by more than its pooled confidence interval. R-ST is exploratory and is compared without changing the D-ST decision rule.

## H2: independent replication

On PowerGraph IEEE24 binary classification, use the V3 stratified 85/5/10 split and nested stratified 1%, 5%, and 20% subsets of the training split. Run the same five model families at diameter depth seven for seeds 42--51. The replication succeeds if D-ST or R-ST beats Local-7 in balanced accuracy at both 1% and 5%, with exact paired p<0.05 for at least one spanning variant after Holm correction across the two variants.

## H3: cycle optimization diagnosis

At n=40 and n=64, run A-ST, D-ST, and R-ST for seeds 0--2 with one restart, 120 epochs and patience 20. Log per epoch: validation loss/accuracy, real/decoy conductance ratio for every structural refresh, conductance-network gradient norm, marginal range, and structural factorization count. This is diagnostic, not a new accuracy claim.

## H4: periodic refresh

R-ST uses exactly two spanning factorizations per forward pass at depth >=4. On the cycle diagnostic, it is successful if it exceeds D-ST mean accuracy at both n=40 and n=64. On each real low-data task, report its accuracy/RMSE and epoch time relative to D-ST and Local. All results are reported regardless of outcome.

## Execution order

Correctness tests, Case118 epoch-matched audit, Case118 step-matched audit, cycle diagnostics, PowerGraph replication, then summaries. Atomic checkpoints and per-seed JSON writes are mandatory. If the 48-hour budget is reached, stop only between complete seeds and record every unrun item in `results_v6/deviations.md`.
