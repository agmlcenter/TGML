# Scope and deviations

- V12 is a new method evaluation: cached resistance with a learned local
  correction, not learned spanning-tree attention. Earlier failures remain
  part of the record.
- ZINC was selected using earlier evidence. This does not create an unseen
  dataset; new seeds do not address dataset-level selection bias.
- V11 hidden128 would exceed 500k parameters for the hybrid on ZINC. V12
  selects widths from parameter counts, giving wider fixed-RD controls and
  identical capacity for the two hybrids. No score-based width selection.
- Cached GPU evaluation batches use size256 for all models. This changes
  evaluation batching from V10 (1024), not training batching. Batch-independent
  inference is tested.
- The runtime limit is a resource limit, not an early win/lose stopping rule.
  The summary explicitly lists every incomplete model/seed.
- 2026-12-01: user authorized resumption after an unexpected power outage.
  The launcher excludes downtime since the last saved progress from the
  original budget (approximately 18 hours remain). Original start time and
  source manifest are preserved; previous/new deadlines and the adjustment
  are recorded in driver_status.json. Training protocol and completed results
  are unchanged. The interrupted fixed-RD seed64 resumes from epoch70.
