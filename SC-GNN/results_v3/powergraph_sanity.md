# PowerGraph IEEE24 sanity comparison

The PowerGraph paper reports its best IEEE24 binary model as a three-layer, 32-hidden Transformer with balanced accuracy **0.9828 ± 0.0056**, averaged over five seeds.

Primary source: [PowerGraph, NeurIPS 2024, Table 5](https://papers.neurips.cc/paper_files/paper/2024/file/c7caf017cbbca1f4b368ffdc7bb8f319-Paper-Datasets_and_Benchmarks_Track.pdf).

## Protocol alignment and differences

| Item | PowerGraph paper | SC-GNN v3 |
|---|---|---|
| Task | IEEE24 binary cascading-failure classification | Same |
| Primary metric | Balanced accuracy | Same |
| Split proportions | 85% / 5% / 10% | Same |
| Seeds | 0, 100, 300, 700, 1000 in released code | 42–51, mandated by v3 plan |
| Number of seeds | 5 | 10 |
| Epochs | 50 with LR scheduler | 60 with identical early stopping for all models |
| Batch size | 16 for graph tasks | 128 |
| Architecture search | layers {1,2,3}, hidden {8,16,32}; best model reported | fixed three-layer width-64 controls; deep controls use diameter depth |
| Edge features | Edge-aware GINE/Transformer; GAT implementation as released | Edge-aware GAT, local gate and GraphGPS; GCN and spanning conductance scorer use node/topology paths described in JSON |
| Test instances | Official archive | Same archive, but exact membership differs with seed |

Because seed identities, batch size, model width, scheduling, and exact split membership differ, numerical comparison is a sanity check rather than a strict reproduction. Final v3 numbers will be inserted after all ten seeds complete; per-seed results remain in `results_v3/powergraph_ieee24.json`.

## Completed v3 comparison

The paper's 0.9828 ± 0.0056 is reproduced here only as an external sanity reference; the protocol differences above prevent a paired significance claim.

| V3 model | Mean balanced accuracy ± 95% t-CI | Difference from paper point estimate |
|---|---:|---:|
| gcn | 0.973763 ± 0.005906 | -0.009037 |
| gat | 0.977255 ± 0.004042 | -0.005545 |
| deep_gat | 0.979416 ± 0.006393 | -0.003384 |
| local_gate | 0.986735 ± 0.002483 | +0.003935 |
| deep_local_gate | 0.988579 ± 0.001611 | +0.005779 |
| fixed_er | 0.983147 ± 0.003041 | +0.000347 |
| physical_er_gate | 0.984388 ± 0.002584 | +0.001588 |
| physical_er_feature | 0.988821 ± 0.001614 | +0.006021 |
| graphgps | 0.984605 ± 0.003781 | +0.001805 |
| st_a | 0.987700 ± 0.002265 | +0.004900 |
| st_d | 0.986665 ± 0.002374 | +0.003865 |
