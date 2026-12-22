# V11 deviations and scope

V11 is a new focused plan, not another full V10 sweep. ZINC and additional
benchmarks are excluded upfront to respect the one-day constraint.
No V10 files are modified. Runtime missingness and failures will be recorded
in driver_status.json, task JSONs, and SUMMARY.md; not silently omitted.

On 2026-12-22, the one missing run (cycle3, rd_local, seed 61) was completed.
It had been interrupted when the 5.5-hour limit of its stage expired. The code,
settings and seed are those of the plan, but the time limit was exceeded and
all other results were already known. The worker `scripts/run_v11.py` was
called directly with a new deadline. The other 59 cycle3 runs are unchanged.
With all ten pairs, the four Holm-corrected values of H1 are 0.084 and 0.008 on
cycle3 (against rd and rd_local) and 0.012 and 0.055 on cycle4. Before, they
were 0.168, not available, 0.016 and 0.082.
