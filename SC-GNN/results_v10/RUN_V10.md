# Running V10 on the RTX 5060 Ti machine

The protocol is in `PREREGISTRATION.md`.

## Run it

```
git pull
python scripts/run_v10_all.py
```

- **Python.** The driver re-launches itself under the project `.venv` if one exists.
- **Downloads.** It needs internet once. The counting data is about 20 MB from GitHub, checksum-verified, and goes to `data/count_v10/`. ZINC reuses `data/real_v8/zinc`, which V9 already downloaded.
- **Resuming.** It is safe to interrupt. Re-running the same command resumes from `results_v10/<task>.json`.
- **Optional self-check first.** `python scripts/run_v10_all.py --smoke` runs the whole pipeline on tiny data in about 2-5 minutes and writes to `results_v10/smoke_run/`, which git ignores.

## What it does

1. **Preflight.**
   - Records the environment.
   - Downloads and checks the data.
   - Runs 1 epoch of all 4 models on every task.
   - A counting task that fails stops the run. ZINC is skipped (recorded in `skipped.json`) if it cannot load.
2. **Phase 1.**
   - Trains `mpnn`, `spd` and `rd` on all 10 tasks with 10 seeds, task by task (cycles first, then ZINC, then graphlets).
   - Each counting task has a budget of at most 6 h and ZINC at most 12 h; budgets stop between seeds.
   - `SUMMARY.md` is refreshed after every task, so partial results are readable at any time.
3. **Phase 2.** Trains `rd_learned` (exploratory) with at most 2 h per task. Pass `--skip-learned` to omit it.
4. **Summary.** `results_v10/SUMMARY.md` and `decision.json` apply the preregistered rule mechanically.

## Expected time

The CPU pilot ran at about 0.15-0.6 s per epoch. Counting runs stop early, typically after a few hundred epochs; ZINC is about 1-3 s per epoch on GPU. The expected total is about 1-2 days. Primary results for the cycle tasks, the ones that decide V10, come first, in the first few hours.

## When it finishes

Commit `results_v10/`. Logs, preflight output and smoke runs are git-ignored. Then push.
