# V5 cycle-barrier results

## n=24

| Model | Mean ± 95% t-CI | Seed successes | Restart success | Mean rho |
|---|---:|---:|---:|---:|
| gcn | 0.4960 ± 0.0000 | 0/10 | 0.0% | nan |
| gat | 0.4960 ± 0.0000 | 0/10 | 0.0% | nan |
| local_gate | 0.4960 ± 0.0000 | 0/10 | 0.0% | 1.069 |
| degree_gate | 0.4960 ± 0.0000 | 0/10 | 0.0% | 1 |
| fixed_er | 0.9940 ± 0.0010 | 10/10 | 100.0% | 1 |
| stopgrad | 0.9952 ± 0.0010 | 10/10 | 100.0% | 0.9251 |
| st_a | 1.0000 ± 0.0000 | 10/10 | 100.0% | 0.4655 |
| st_d | 1.0000 ± 0.0000 | 10/10 | 100.0% | 0.316 |
| oracle_local | 0.4960 ± 0.0000 | 0/10 | 0.0% | 0.0001 |
| oracle_st | 1.0000 ± 0.0000 | 10/10 | 100.0% | 0.0001 |

Holm-corrected exact paired Wilcoxon:

- st_d vs fixed_er: exact p=0.00195312, Holm p=0.00585938
- st_d vs stopgrad: exact p=0.00195312, Holm p=0.00585938
- st_d vs local_gate: exact p=0.00195312, Holm p=0.00585938
- st_a vs fixed_er: exact p=0.00195312, Holm p=0.00585938
- st_a vs stopgrad: exact p=0.00195312, Holm p=0.00585938
- st_a vs local_gate: exact p=0.00195312, Holm p=0.00585938

Colour-blind audit:

- fixed_er_blind: mean=0.8604; values=0.860, 0.854, 0.858, 0.862, 0.868
- gin_blind: mean=0.4992; values=0.496, 0.504, 0.496, 0.496, 0.504

## n=40

| Model | Mean ± 95% t-CI | Seed successes | Restart success | Mean rho |
|---|---:|---:|---:|---:|
| gcn | 0.4720 ± 0.0000 | 0/10 | 0.0% | nan |
| gat | 0.4720 ± 0.0000 | 0/10 | 0.0% | nan |
| local_gate | 0.4720 ± 0.0000 | 0/10 | 0.0% | 1.019 |
| degree_gate | 0.4720 ± 0.0000 | 0/10 | 0.0% | 1 |
| fixed_er | 0.6216 ± 0.0123 | 0/10 | 0.0% | 1 |
| stopgrad | 0.6482 ± 0.0185 | 0/10 | 0.0% | 0.9181 |
| st_a | 1.0000 ± 0.0000 | 10/10 | 93.3% | 0.6061 |
| st_d | 0.8054 ± 0.0760 | 2/10 | 6.7% | 0.2144 |
| oracle_local | 0.4720 ± 0.0000 | 0/10 | 0.0% | 0.0001 |
| oracle_st | 1.0000 ± 0.0000 | 10/10 | 100.0% | 0.0001 |

Holm-corrected exact paired Wilcoxon:

- st_d vs fixed_er: exact p=0.00195312, Holm p=0.00585938
- st_d vs stopgrad: exact p=0.00195312, Holm p=0.00585938
- st_d vs local_gate: exact p=0.00195312, Holm p=0.00585938
- st_a vs fixed_er: exact p=0.00195312, Holm p=0.00585938
- st_a vs stopgrad: exact p=0.00195312, Holm p=0.00585938
- st_a vs local_gate: exact p=0.00195312, Holm p=0.00585938

Colour-blind audit:

- fixed_er_blind: mean=0.4920; values=0.500, 0.482, 0.476, 0.506, 0.496
- gin_blind: mean=0.4720; values=0.472, 0.472, 0.472, 0.472, 0.472

## n=64

| Model | Mean ± 95% t-CI | Seed successes | Restart success | Mean rho |
|---|---:|---:|---:|---:|
| gcn | 0.5000 ± 0.0000 | 0/10 | 0.0% | nan |
| gat | 0.5000 ± 0.0000 | 0/10 | 0.0% | nan |
| local_gate | 0.5000 ± 0.0000 | 0/10 | 0.0% | 1.01 |
| degree_gate | 0.5000 ± 0.0000 | 0/10 | 0.0% | 1 |
| fixed_er | 0.4950 ± 0.0109 | 0/10 | 0.0% | 1 |
| stopgrad | 0.5012 ± 0.0066 | 0/10 | 0.0% | 1.025 |
| st_a | 0.9224 ± 0.1238 | 8/10 | 63.3% | 0.9406 |
| st_d | 0.5302 ± 0.0611 | 0/10 | 0.0% | 0.9712 |
| oracle_local | 0.5000 ± 0.0000 | 0/10 | 0.0% | 0.0001 |
| oracle_st | 1.0000 ± 0.0000 | 10/10 | 100.0% | 0.0001 |

Holm-corrected exact paired Wilcoxon:

- st_d vs fixed_er: exact p=0.171875, Holm p=0.515625
- st_d vs stopgrad: exact p=0.644531, Holm p=0.875
- st_d vs local_gate: exact p=0.4375, Holm p=0.875
- st_a vs fixed_er: exact p=0.00195312, Holm p=0.00585938
- st_a vs stopgrad: exact p=0.00195312, Holm p=0.00585938
- st_a vs local_gate: exact p=0.00390625, Holm p=0.00585938

Colour-blind audit:

- fixed_er_blind: mean=0.4976; values=0.484, 0.500, 0.502, 0.500, 0.502
- gin_blind: mean=0.5000; values=0.500, 0.500, 0.500, 0.500, 0.500
