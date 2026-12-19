# Run V8 on the 5060 Ti machine

```
git pull
python scripts/run_v8_all.py
```

Safe to interrupt (Ctrl+C, reboot) and re-run the same command: finished work is never recomputed. Keep the PC awake and plugged in. Needs internet once (dataset downloads: ZINC, Peptides-struct, NCI1). Same Python environment as V7; nothing new to install.

## What it does
1. **Preflight** (~10 min): smoke-tests every model on every dataset, both stages. A dataset that cannot be downloaded or loaded is skipped and listed in `skipped.json` (it is never replaced). A real code error aborts with `PREFLIGHT FAIL`.
2. **Stage A, pre-screen** (validation only, first 2000 train graphs; test split never touched): `local_gate` vs `fixed_feature` vs `fixed_er`, 3 seeds, per dataset. Rough budget 2-6 h in total.
3. **Selection** by the preregistered rule (>= 3% gain and >= 2/3 seeds), at most 2 datasets. The driver prints a **cost forecast** for Stage B from the measured timings and skips (and records in `infeasible.json`) any dataset forecast above 40 h.
4. **Stage B**: `st_a_stable` vs `gcn`, `gin`, `gat`, `local_gate`, `fixed_er`, `stopgrad` (+ `gps` as reference), 10 seeds, per selected dataset. Seed-major, stops only between complete seeds (default cap 48 h per dataset; `--full-hours N`).
5. `results_v8/SUMMARY.md`: the preregistered win rule applied mechanically. Fewer than 10 paired seeds = "INCOMPLETE", never a verdict.

## If the pre-screen selects nothing
That is a result, not a failure: the summary says "no dataset showed a resistance signal" and Stage B does not run. Do not rerun with other datasets or thresholds; that would be dataset shopping.

## Commit these when done
`results_v8/SUMMARY.md`, `prescreen_*.json`, `full_*.json`, `selection.json`, `infeasible.json`, `skipped.json`, `environment.json`, `driver_status.json`. Logs and checkpoints are git-ignored. Progress lives in the JSON files: do not delete them between runs.

Quick sanity check of the whole pipeline on tiny data (CPU or GPU, ~1 min): `python scripts/run_v8_all.py --smoke`
