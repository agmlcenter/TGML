# Automatic V16 to V17 handoff

Resume_V16.cmd starts V16 and the lightweight V17 waiting process. Pause_V16.cmd requests a pause for both. After a reboot, double-click Resume_V16.cmd. After V16 finishes, Resume_V17.cmd alone also works if V16 has no pause flag. There is no system startup task. Each driver holds an exclusive lock. Check driver_status.json in both result folders.

The waiting process checks every 15 seconds for V16 to finish, then verifies all 80 non-smoke result files and both profiling reports. A failed gate leaves a diagnostic in driver_status.json. A DONE marker suppresses repeat work.

V17 is descriptive. It reuses V11 best validation checkpoints for seeds 52–61 across triangle, four-cycle, six-cycle and four-clique tasks. The analysis uses the first 32 validation graphs per task, normalized MAE, evaluation mode, and gradient norms of the pre-clipping conductance logits. Quantiles and layer diagnostics are saved per seed. The cycle illustration uses seed 52. The ZINC illustration uses one new learned RD fit with seed 42 under V16 ZINC settings. The training checkpoint is saved after every epoch. Both illustrations use the first connected graph with a cycle and a bridge in the selected validation prefix, and the final layer at initialization and at the best validation epoch. Raw per-edge arrays contain u, v, conductance, resistance. Outputs include figure1.pdf, figure1.png and SUMMARY.md.

If the queue is interrupted, completed diagnostic JSONs and training epochs are reused. The local V11 checkpoints and V16 ZINC cache must be retained.
