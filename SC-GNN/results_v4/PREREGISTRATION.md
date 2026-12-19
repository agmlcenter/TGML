# SC-GNN V4 preregistration

Date frozen: 13 November 2026 (Asia/Tehran), before any V4 experiment was run.

## Scope and immutable decision rule

V4 closes three reviewer-facing gaps left by V3: synthetic necessity of global structure, depth-matched real-data comparisons, and clean comparable runtime measurement. Results will be reported whichever way the hypotheses turn out. The model set, thresholds, and decision criteria below will not be changed after observing V4 test results.

## H1 — Synthetic necessity of global structure

There exists an `n` at fixed message-passing depth `L = 4` where oracle local has mean test accuracy at most 60% while oracle ST has mean test accuracy at least 99%. At the smallest qualifying `n`, D-ST beats local gate, Fixed ER, and stop-gradient with Holm-corrected exact paired Wilcoxon `p < 0.05` over seeds 0–9.

The oracle sweep tests `n ∈ {24, 40, 64, 96, 128}` with `k = n/2`, five seeds, and the frozen V3 fixed-k recipe. If no size qualifies, the sweep extends to `n = 192` and then `n = 256`. If neither qualifies, the full-control run stops and the negative result is reported. At `n = 40`, oracle local depth is additionally swept over `L ∈ {2, 3, 4, 6, 8}`.

## H2 — Real data, depth matched

Deep D-ST at graph-diameter depth is not worse than deep local gate and GraphGPS on PowerGraph IEEE24 and OPFData Case14. Diameter depth is seven for IEEE24 and six for topology-perturbed Case14. Exact paired Wilcoxon results will be reported whichever direction the difference takes.

## H3 — Learned spanning marginal as an edge feature

A diameter-depth local gate augmented with the learned D-ST layer-1 spanning marginal beats the plain diameter-depth local gate, with Holm-corrected exact paired Wilcoxon `p < 0.05` on at least one of the two real tasks.

## Frozen training and evaluation protocol

- Real data: seeds 42–51, the exact V3 splits and features, AdamW learning rate `1e-3`, dropout `0.1`, weight decay `1e-4`, 60 epochs, patience 12, and no hyperparameter search.
- Synthetic full controls: seeds 0–9, fixed `k`, four layers, width 64, three restarts selected only by validation loss, 120 epochs, and patience 20.
- Synthetic oracle sweep: five seeds per condition, otherwise the same frozen architecture and restart rule.
- Exact-pair G1 leakage is audited at every new `n`; exact twins make the uncolored class distributions identical by construction.
- Uncertainty: mean with two-sided 95% Student-t interval.
- Inference: exact two-sided paired Wilcoxon signed-rank tests with Holm correction.
- Synthetic reliability reports both best-of-three seed accuracy and the fraction of all 30 individual restarts above 95%.

## Real-data model constraints

- Deep D-ST and deep A-ST use diameter depth.
- Width is adjusted so each deep spanning model is within ±10% of the corresponding deep local gate parameter count.
- If one deep A-ST seed exceeds three times the clean deep-local runtime, PowerGraph deep A-ST is stopped; OPFData deep A-ST remains, and the deviation is recorded.
- Hybrid learned-c uses one differentiable D-ST conductance/marginal computation, appends that marginal to edge features, and uses a deep local gate for message weights.
- Deep Physical-ER feature uses the same diameter depth.
- PowerGraph physical-proxy sensitivity clips standardized `|x|` below 0.05 and is compared against the unclipped Physical-ER feature.

## Execution order

1. Clean runtime benchmark.
2. Synthetic oracle and leakage sweep.
3. Full controls at the smallest qualifying `n`.
4. Deep spanning real-data models.
5. Hybrid and deep Physical-ER-feature real-data models.
6. Optional synthetic gap curve.
7. Final statistics and report.

Minimum acceptable V4 if time becomes limiting: preregistration, clean runtime, oracle sweep, qualifying full synthetic controls, and deep spanning real-data models. No omitted model or seed will be hidden.
