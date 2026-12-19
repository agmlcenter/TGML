# V5 preregistration

Committed before any V5 experiment is run.

## Hypotheses

H1 (provable barrier). On the cycle task (Part 1): oracle local ≤ 55% and oracle ST ≥ 99%. D-ST exceeds 95% test accuracy in at least 8 of 10 seeds and beats Fixed ER, stop-gradient and local gate, with Holm-corrected exact paired Wilcoxon p < 0.05.

H2 (scale). On OPFData case118 and case500, D-ST at depth 8 has lower RMSE than the depth-8 local gate (paired Wilcoxon p < 0.05). The relative gap (local − D-ST)/local increases with grid size across {14, 30, 57, 118, 500}. Secondary: D-ST vs GraphGPS, and vs the best local model of any tested depth.

H3 (topology shift). Trained on unperturbed topology and tested on N-1 perturbed topology (case118), D-ST has lower OOD RMSE than both the depth-matched local gate and GraphGPS (p < 0.05), and a smaller degradation ratio (OOD RMSE / in-distribution RMSE).

H4 (sample efficiency). With 1% and 5% of the case118 training set, D-ST beats the depth-matched local gate (p < 0.05).

Decision rule: report every outcome as is. Do not change models, sizes or criteria after seeing test results.
