# Running V13 on the RTX 5060 Ti machine

```
git pull
python scripts/run_v13_all.py
```

The driver re-launches itself under the project `.venv`. ZINC reuses `data/real_v8/zinc` from earlier runs.

**Optional self-check first (about 2 minutes):** `python scripts/run_v13_all.py --smoke`. It writes to `results_v13/smoke_run/`, which git ignores.

## What happens

1. **Preflight (a few minutes).** Trains each of the 3 models for 3 epochs on the full data. This checks everything works and measures seconds per epoch; the forecast is written to `forecast.json` and printed.
2. **Seed 0 of `grit` and `grit_rd`, side by side.** This is the **kill gate**: if our GRIT reproduction is worse than test MAE 0.067, the run stops there.
3. **Remaining seeds,** in the preregistered block order, two runs at a time. `SUMMARY.md` is refreshed after every block.

## Checking progress

| file | contents |
|---|---|
| `results_v13/progress/*.json` | per-run epoch, best validation MAE and test MAE at that epoch |
| `results_v13/logs/*.log` | full training logs |
| `results_v13/driver_status.json` | kill-gate result and deadline |

## Interruptions

A power cut, a reboot or Ctrl+C are all safe: run the same command again. Finished runs are skipped, and unfinished runs resume from their last epoch.

The 144 h budget counts from the first launch. To extend it, use `python scripts/run_v13_all.py --hours 170`.

## When done (or whenever you want an update)

Commit `results_v13/` and push. Checkpoints, logs, progress, preflight output and smoke runs are git-ignored; the `runs/*.json` result files, `SUMMARY.md` and `decision.json` are what I need.
