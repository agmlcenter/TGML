# Weighted-global synthetic mechanism test

Each graph contains a marked query edge in parallel with 2--5 long disjoint paths. A hidden nonlinear symmetric function maps endpoint features to positive conductances. The regression target is the query edge's weighted spanning-tree marginal, computed independently from the series/parallel resistance formula.

The topology-OOD split uses longer paths (9--14 rather than 4--8 edges); the feature-OOD split increases the node-feature standard deviation from 1.0 to 1.6.

| Model | Split | MAE | R2 (95% CI) | Accuracy (95% CI) | Conductance rho |
|---|---|---:|---:|---:|---:|
| GCN | ID | 0.0890 | 0.3940 +/- 0.0153 | 0.736 +/- 0.008 | -- |
| GCN | Topology OOD | 0.1472 | -0.6322 +/- 0.1238 | 0.555 +/- 0.018 | -- |
| GCN | Feature OOD | 0.1066 | 0.3978 +/- 0.0158 | 0.721 +/- 0.007 | -- |
| GAT | ID | 0.0395 | 0.8776 +/- 0.0364 | 0.888 +/- 0.008 | -- |
| GAT | Topology OOD | 0.0618 | 0.6726 +/- 0.0896 | 0.811 +/- 0.054 | -- |
| GAT | Feature OOD | 0.0572 | 0.8130 +/- 0.0125 | 0.870 +/- 0.012 | -- |
| Learned local weight | ID | 0.0757 | 0.5878 +/- 0.0055 | 0.747 +/- 0.005 | 0.9932 |
| Learned local weight | Topology OOD | 0.1008 | 0.1729 +/- 0.0093 | 0.682 +/- 0.004 | 0.9929 |
| Learned local weight | Feature OOD | 0.0909 | 0.5332 +/- 0.0239 | 0.792 +/- 0.004 | 0.9756 |
| Fixed spanning | ID | 0.1031 | 0.2361 +/- 0.0003 | 0.680 +/- 0.000 | -- |
| Fixed spanning | Topology OOD | 0.0946 | 0.2997 +/- 0.0001 | 0.775 +/- 0.001 | -- |
| Fixed spanning | Feature OOD | 0.1225 | 0.2500 +/- 0.0001 | 0.670 +/- 0.000 | -- |
| Learned spanning | ID | 0.0032 | 0.9986 +/- 0.0009 | 0.985 +/- 0.003 | 0.9999 |
| Learned spanning | Topology OOD | 0.0029 | 0.9984 +/- 0.0012 | 0.998 +/- 0.002 | 0.9999 |
| Learned spanning | Feature OOD | 0.0134 | 0.9837 +/- 0.0102 | 0.975 +/- 0.012 | 0.9997 |

## Interpretation

The local-weight model recovers the hidden conductance law but cannot account for remote parallel paths. Fixed spanning sees the complete topology but misses feature-dependent resistance. The combined model recovers both the conductance law and the global marginal, including under topology and feature shift.

Analytical target versus exact effective-resistance maximum error: 5.960e-08.
