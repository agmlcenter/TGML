# V14 sparse GRIT validation pilot

Frozen before launch on 14 December 2026. Can unit-conductance resistance
select a smaller set of attention pairs while retaining validation accuracy?
The experiment uses ZINC-12k, the same benchmark examined in V10–V13.

Use the full official validation split and 2,500 training molecules sampled
without replacement by NumPy RNG 14. Both initialization seeds (14 and 15)
use the same subset. Each seed runs full GRIT and four sparse variants at
25%, 10% and 50% in that order. No test split is loaded or scored.

For each query keep self and all original bonds, then fill up to ceil(p*n)
keys with random keys, nearest shortest paths, highest summed random-walk
probability at steps 1–20, or smallest effective resistance. Break ties
with seeded random numbers. Masks are static per molecule and seed. Report
actual density because mandatory pairs and rounding can exceed the target.
All methods use identical GRIT inputs including RRWP, layers and heads.
Resistance affects pair selection only. Selected pair indices and features
are cached in RAM. Preprocessing still uses dense matrices per molecule.

Train 40 epochs from scratch per condition, AdamW, V13 batch 32, LR .001,
weight decay .00001, clip 1, two warmup epochs and cosine decay. Match
initial weights and shuffled batches within seed. Select lowest validation
MAE. This shortened schedule screens ideas and cannot be compared directly
to the 2,000-epoch V13 test numbers. No significance claims from two seeds.

Record preparation seconds, synchronized training and inference time, total
elapsed time including preparation and checkpointing, peak allocated CUDA
memory, actual pair fraction, per-epoch history and per-seed results.
Use one worker for comparable timing. The primary screen at 25% requires
mean resistance MAE within 5% of full, lower than each sparse control,
and at least 20% lower mean end-to-end time than full. Other densities are
exploratory. Report all conditions and require both seeds for a decision.
