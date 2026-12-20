# Running V19

Double-click `Resume_V19.cmd` (or run `python scripts/run_v19_all.py`). It runs stage A, then stage B, and can be
re-launched at any time: finished fits are skipped and an unfinished fit resumes from its last checkpoint.

- **Pause:** double-click `Pause_V19.cmd` and wait until `results_v19/driver_status.json` says `paused`.
  Resume with `Resume_V19.cmd` (it removes the pause flag).
- **After a power cut or reboot:** just run `Resume_V19.cmd` again.
- **Stage A only:** `python scripts/run_v19_all.py --stages A`.
- **Progress:** `results_v19/driver_status.json` (current fit, epoch, seconds per epoch, fits completed) and
  `results_v19/SUMMARY.md` (updated after every fit). Tests appear once a family has all its seeds.
- **Before the first launch (optional, 2 minutes):** `python scripts/run_v19_all.py --smoke` checks that every
  model trains, checkpoints and reports on a 64-graph subset. Its outputs go to `results_v19/smoke`.
- **If something fails:** the driver writes `failed` to `driver_status.json` and the traceback to the newest
  `results_v19/launcher_*.err`. A run-time CUDA error is retried once automatically.

Keep `data/real_v8/zinc` (the ZINC download), `data/v19` (the feature cache, built on first launch in a few
minutes) and `results_v19/checkpoints` on disk until the run has finished.

Files: `runs/<stage>_<model>_<seed>.json` hold one result each with its training history; `stats.json` holds the
preregistered tests; `data_manifest.json` holds dataset fingerprints.
