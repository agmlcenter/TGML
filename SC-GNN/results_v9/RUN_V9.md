# Run V9 on the 5060 Ti machine

```
git pull
python scripts/run_v9_all.py
```

Safe to interrupt and re-run the same command (finished work is never recomputed). Keep the PC awake. Same environment as V8; it reuses the V8 downloads in `data/real_v8/` and deletes and re-downloads a corrupt ZINC archive automatically (the V8 ZINC failure).

## What it does
1. **Preflight** (~10-20 min): smoke-tests all 6 models on every dataset in both stages, on 256 graphs (so large graphs hit GPU memory early). Unloadable datasets are skipped and listed in `skipped.json`; a code error aborts with `PREFLIGHT FAIL`.
2. **Stage A, kill test** (validation only, first 2000 train graphs, 3 seeds): GPS-style transformer with no bias vs fixed resistance bias vs **learned** resistance bias. A dataset passes only if *learned* beats both by >= 2% in >= 2/3 seeds.
3. **Cost gate**: Stage B forecast from measured timings; anything above 40 h is skipped (`infeasible.json`).
4. **Stage B** (10 seeds, full data) on at most 2 passing datasets, plus references `gps_pyg`, `gin`, `local_gate`.
5. `results_v9/SUMMARY.md` applies the win rule: learned beats fixed **and** none, Holm p < 0.05.

If Stage A kills it, that is the answer (about 2-5 GPU hours spent); do not rerun with other datasets or thresholds.

## Commit when done
`results_v9/SUMMARY.md`, `prescreen_*.json`, `full_*.json`, `selection.json`, `infeasible.json`, `skipped.json`, `environment.json`, `driver_status.json`. Logs, checkpoints and smoke folders are git-ignored.

Pipeline self-check on tiny data (~2 min): `python scripts/run_v9_all.py --smoke`
