# V15 daily operation

Double-click Resume_V15.cmd in the repository after reboot. It clears the pause flag and launches a hidden process using the project virtual environment. There is no Windows startup task. A file lock guards against duplicate drivers.

For a planned shutdown double-click Pause_V15.cmd. Wait until driver_status.json says paused. During preparation this can take longer than one epoch. After a sudden outage the status file can be stale. Use Resume_V15.cmd even if that file still says running.

The command-line alternative is to remove results_v15/PAUSE if present and run `python scripts/run_v15_all.py`. Use the same checkout and environment. The driver skips completed result files, restores the most recent complete epoch and repeats any unfinished epoch. It saves CPU and CUDA random states, batch order generator, optimizer, scheduler, model, best validation weights and history. CUDA reductions can vary slightly across restarts. Keep the local checkpoints and data folders. They are excluded from Git.

- driver_status.json lists the active fit and completion count.
- progress.json records the last checkpointed epoch.
- launcher*.log and launcher*.err contain output and errors.
- runs/ contains per-fit test results and histories. SUMMARY.md updates after each fit.
- smoke/ contains a separate validation-only recovery check. Its test_mae field is a validation placeholder and must never be pooled with full results.

The primary block contains 20 fits, then 60 PairGNN controls and 10 GD adaptations. See PREREGISTRATION.md. Only V15 is in this queue.
