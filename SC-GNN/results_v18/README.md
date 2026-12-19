# V18 operation
Double-click Resume_V18.cmd from the repository after reboot, or run `python scripts/run_v18_all.py` with the pause flag cleared. For a planned shutdown double-click Pause_V18.cmd and wait for driver_status.json to show paused. No Windows startup task is installed. A lock blocks duplicate launches. The status file may be stale after an outage.

The queue uses the local PyTorch CUDA environment. Keep data/v18, the Peptides-struct cache under data/LRGB/peptides-struct/pairs-v15, the V15 sum-pooling result files, and results_v18/checkpoints. The raw OGB files are verified against the pinned checksums. The V15 prep and training scripts provide the graph conversion and checkpoint helpers.

Training saves atomically every epoch, including model, optimizer, scheduler, random states, history, and best validation weights. A restart reruns any incomplete epoch. Distance matrices are cached by shard for GD. A resumed run skips completed fit JSONs. Check launcher*.err if the driver fails.

- driver_status.json records the queue position.
- progress.json records the most recent checkpoint. For MOLHIV, train is binary cross entropy and val is ROC-AUC. For Peptides both are MAE.
- runs/ stores per-seed results and synchronized timings.
- SUMMARY.md and stats.json update after each fit. Reported p-values wait for complete families.
- smoke/ holds a separate validation-only execution check. Its test fields are validation placeholders excluded from all analyses.

The original V15–V17 models retain sum pooling by default for PairGNN and MAE selection in the common fit helper. V18 requests mean pooling explicitly and switches to maximization for classification.
