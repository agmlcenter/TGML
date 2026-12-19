# Run V7 on the 5060 Ti machine

```
git pull
python scripts/run_v7_all.py
```

That is the whole thing. It is safe to interrupt (Ctrl+C, reboot, power cut) and re-run the same command: finished seeds are never recomputed and never overwritten.

## What it does, in order
1. **Preflight** (~5-10 min): checks packages and the GPU, checks the numerics, downloads ECHO-Synth (~70 MB, needs internet once), then smoke-tests *every* model of both pipelines for 1 epoch. If anything is wrong it stops with `PREFLIGHT FAIL: ...` before wasting hours. Fix or send me the message.
2. **gate64** -> **echo** -> **gate96** -> **gate128** (default budgets 8 h / 10 h / 8 h / 8 h; each stops only between complete seeds). Total can be long (up to ~34 h worst case). To run only the primary test first: `python scripts/run_v7_all.py --stages gate64`.
3. `scripts/summarize_v7.py` writes `results_v7/SUMMARY.md` (also runnable any time, mid-run: `python scripts/summarize_v7.py`).

## Needs
- `pip install -r requirements.txt` in the same environment as before (torch with CUDA for the 5060 Ti, torch-geometric, scipy, networkx). Nothing new is required.
- Keep the PC awake (disable sleep) and plugged in.

## Files you get back (commit these)
`results_v7/SUMMARY.md`, `cycle_n64.json`, `cycle_n96.json`, `cycle_n128.json`, `echo_synth_diam.json`, `environment.json`, `driver_status.json`, `deviations.md`. Logs (`results_v7/logs/`), checkpoints and preflight scratch are git-ignored.

## If something goes wrong
- `results_v7/driver_status.json` shows each stage: running / done / crashed(exit N).
- Full logs: `results_v7/logs/<stage>.log`. Re-running the same command resumes after a crash (the driver itself retries each crashed stage twice).
- Do **not** delete `results_v7/*.json` between runs; that is where progress lives.
- Do not change hyperparameters mid-way; this is a preregistered run.
