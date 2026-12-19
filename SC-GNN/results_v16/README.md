# Running V16
Double-click Resume_V16.cmd after reboot. For planned shutdown double-click Pause_V16.cmd and wait for driver_status.json to say paused. Status may be stale after sudden power loss. A file lock guards against duplicate launches. The same driver resumes from the latest completed epoch, skips finished JSONs and reuses JL batches cached in data/v16. Keep that folder and results_v16/checkpoints on disk.

The queue runs ZINC then Peptides-struct. Each dataset runs SPD, exact, JL32 and JL64 with ten seeds each. Results update in SUMMARY.md after each fit. Epoch training times exclude the first epoch in the mean. Test time is one synchronized pass per seed. The peak includes resident batches. Preparation caches use the existing V15 dataset and the ZINC subset.

After the fits, the driver separately profiles the first four training batches per dataset. SPD times cover two-hop discovery. Resistance times are incremental after pair selection. Timings exclude archive loading, graph construction, disk I/O, and transfers. Memory profiling compares one forward and backward on the first batch, excluding model and resident data allocations. The projection implementation uses sparse PCG but constructs dense adjacency first. These measurements do not establish end-to-end sparse scaling. The experiment uses one projection realization per graph across seeds.

Run .venv/Scripts/python.exe scripts/check_v16.py after the ZINC cache is created for CPU checks.
