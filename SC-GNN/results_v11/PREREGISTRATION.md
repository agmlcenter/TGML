# V11: resistance-feature attribution and learned-resistance replication

Frozen before V11 training, 2026-11-29. Outputs only in results_v11/.

## V10 evidence and limits
Fixed RD beat MPNN and shortest-path pair controls on all four cycles
(10 paired seeds, Holm p=0.015625). Learned RD improved cycle3 (0.0574 to
0.0371) and cycle4 (0.1176 to 0.1016), Holm p=0.01953125, but harmed
clique4 (0.0752 to 0.1305, Holm p=0.03125). Cycle6 was unchanged.
ZINC learned RD has only three seeds and very wide uncertainty.
These results support resistance features, not a general superiority claim
for the original spanning-attention model. V10 bundled node L+ diagonal
features with pair resistance; their respective contributions are unresolved.

## Fixed experiment
Tasks: cycle3, cycle4, cycle6, clique4. Fresh initialization seeds 52--61.
Same published splits and V10 normalization (train+validation target std),
not a new independent dataset. Task selection uses V10 test evidence;
this is a follow-up replication/ablation, not untouched benchmark discovery.
Six models: rd, rd_learned, rd_stopgrad, rd_pair_only, rd_node_only, rd_local.
All have depth 5, width 64, two-hop pairs, batch size 256. Adam lr=0.001,
conductance multiplier 10, no dropout, clip norm 10, scheduler factor .9,
patience 10, minimum lr 1e-5, maximum 1000 epochs, early-stop patience 150
(also stop at minimum lr after 20 unimproved epochs). Exactly V10 recipe.
Validation selects checkpoint; test is evaluated once after training.
No tuning, no replacing failed seeds. All missing/failed runs are enumerated.
Common model weights and post-initialization RNG are identical within a seed
across variants; extra conductance modules retain their zero-output initialization.
This improves pairing over V10's architecture-dependent initialization stream.

rd_pair_only masks node L+ features; rd_node_only masks pair R features.
Allocated maps are retained for matched total parameter counts; inactive
parameters are disclosed. rd_local has exactly the learned-RD MLP count;
it rescales cached pair R using an endpoint MLP, without learned global
factorization. It retains fixed global information and is not a purely local
baseline. rd_stopgrad detaches computed R. At zero-initialized conductances
it cannot learn conductances and is expected to reproduce fixed RD; it is
a gradient-path sanity check, not an independent strong competitor.

## Hypotheses/statistics
H1: learned RD beats fixed RD AND capacity-matched rd_local on cycle3 and
cycle4. Four comparisons in one Holm family, exact two-sided paired signed
rank permutation test; require all 10 pairs, lower mean and adjusted p<.05.
H2: full fixed RD vs pair-only and node-only on all four tasks: eight tests
in a separate Holm family, reported regardless of direction.
H3: learned RD vs fixed RD on cycle6 and clique4: two-test Holm family;
report persistence or reversal of V10's null/adverse effects, no win fishing.
Report mean, 95% t interval, every seed, params, time/epoch, peak allocated
CUDA memory. Incomplete comparisons receive no significance claim.

## Budget and execution
240 planned fits. One CUDA worker, pinned transfers, cached datasets per
task. Preserve batch size/protocol rather than changing statistical budget
for utilization. Synchronized epoch timing excludes first epoch.
Each task gets at most 5.5 wall-clock hours, global training cutoff 23 hours
after launch, leaving one hour for shutdown/report. Checkpoint model,
optimizer, scheduler, RNG and shuffle-generator state atomically every 10
epochs and at a graceful cutoff. Hard watchdog terminates overdue worker;
latest atomic checkpoint survives. Deadline-limited fits are not complete
test results. Expected approximately 16--22 hours based on V10 timings,
not guaranteed completion of every fit. No ZINC extension within this budget.
