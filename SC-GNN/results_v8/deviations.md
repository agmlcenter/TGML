# V8 deviations (append-only)

- 2026-11-25: `scripts/run_v8_all.py` crashed in preflight on Windows (`UnicodeEncodeError`, cp1252 console printing a progress bar). Fixed on the run machine by reconfiguring stdout/stderr to UTF-8 and using the project virtualenv; the run was then resumed. No protocol change.
- 2026-11-25: **ZINC-12k was never evaluated.** Its download produced an invalid archive (`zipfile.BadZipFile`), so it was recorded in `skipped.json` and, as preregistered, not replaced. V8 conclusions cover only Peptides-struct (pre-screen only: gain 2.2%, below the 3% threshold) and NCI1.
- 2026-11-26 (analysis): outcome **no win**. On NCI1 `st_a_stable` is not separable from `local_gate`, `fixed_er` or `stopgrad`; test-error differences against `local_gate` are +0.34 points (95% CI -1.40 to +2.09). The pre-screen gain on the 2000-graph subset (fixed ER 9.1% better than local gate on validation) did not carry over to the full-data test comparison.
