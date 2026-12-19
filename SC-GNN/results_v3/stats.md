# Exact paired statistics

Two-sided paired Wilcoxon p-values use exhaustive sign enumeration after dropping exact-zero differences. Holm correction is applied separately to each family of control comparisons against A-ST and D-ST.

## OPFData Case14

- st_a vs gcn: Holm-adjusted p = 0.0175781
- st_a vs gat: Holm-adjusted p = 0.0175781
- st_a vs deep_gat: Holm-adjusted p = 0.0175781
- st_a vs local_gate: Holm-adjusted p = 0.0175781
- st_a vs deep_local_gate: Holm-adjusted p = 0.0175781
- st_a vs fixed_er: Holm-adjusted p = 0.0175781
- st_a vs physical_er_gate: Holm-adjusted p = 0.0175781
- st_a vs physical_er_feature: Holm-adjusted p = 0.0175781
- st_a vs graphgps: Holm-adjusted p = 0.0175781
- st_d vs gcn: Holm-adjusted p = 0.0175781
- st_d vs gat: Holm-adjusted p = 0.0175781
- st_d vs deep_gat: Holm-adjusted p = 0.0175781
- st_d vs local_gate: Holm-adjusted p = 0.0175781
- st_d vs deep_local_gate: Holm-adjusted p = 0.0175781
- st_d vs physical_er_feature: Holm-adjusted p = 0.0175781
- st_d vs graphgps: Holm-adjusted p = 0.0175781
- st_d vs fixed_er: Holm-adjusted p = 0.550781
- st_d vs physical_er_gate: Holm-adjusted p = 0.550781

## PowerGraph IEEE24

- st_a vs gcn: Holm-adjusted p = 0.0175781
- st_a vs gat: Holm-adjusted p = 0.0175781
- st_a vs deep_gat: Holm-adjusted p = 0.0410156
- st_a vs fixed_er: Holm-adjusted p = 0.292969
- st_a vs physical_er_gate: Holm-adjusted p = 0.419922
- st_a vs graphgps: Holm-adjusted p = 0.929688
- st_a vs physical_er_feature: Holm-adjusted p = 1
- st_a vs deep_local_gate: Holm-adjusted p = 1
- st_a vs local_gate: Holm-adjusted p = 1
- st_d vs gcn: Holm-adjusted p = 0.0175781
- st_d vs gat: Holm-adjusted p = 0.03125
- st_d vs deep_gat: Holm-adjusted p = 0.0957031
- st_d vs fixed_er: Holm-adjusted p = 0.386719
- st_d vs physical_er_feature: Holm-adjusted p = 0.386719
- st_d vs physical_er_gate: Holm-adjusted p = 0.386719
- st_d vs deep_local_gate: Holm-adjusted p = 0.697266
- st_d vs graphgps: Holm-adjusted p = 0.697266
- st_d vs local_gate: Holm-adjusted p = 1

## Synthetic same-color

- st_a vs gcn: Holm-adjusted p = 0.015625
- st_a vs gat: Holm-adjusted p = 0.015625
- st_a vs degree_gate: Holm-adjusted p = 0.375
- st_a vs local_gate: Holm-adjusted p = 0.375
- st_a vs stopgrad: Holm-adjusted p = 0.375
- st_a vs fixed_er: Holm-adjusted p = 0.375
- st_a vs oracle_local: Holm-adjusted p = 0.375
- st_a vs oracle_st: Holm-adjusted p = 1
- st_d vs gcn: Holm-adjusted p = 0.015625
- st_d vs gat: Holm-adjusted p = 0.015625
- st_d vs local_gate: Holm-adjusted p = 0.015625
- st_d vs degree_gate: Holm-adjusted p = 0.015625
- st_d vs fixed_er: Holm-adjusted p = 0.015625
- st_d vs stopgrad: Holm-adjusted p = 0.015625
- st_d vs oracle_local: Holm-adjusted p = 0.015625
- st_d vs oracle_st: Holm-adjusted p = 1

