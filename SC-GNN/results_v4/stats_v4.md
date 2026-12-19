# V4 exact paired statistics

Two-sided paired Wilcoxon signed-rank p-values use exhaustive sign enumeration after exact-zero differences are removed. Holm correction is applied within each preregistered comparison family.

## OPFData Case14

- deep_st_d vs deep_local_gate: exact p = 0.00195312; Holm p = 0.00976562
- deep_st_d vs deep_gat: exact p = 0.00195312; Holm p = 0.00976562
- deep_st_d vs st_d: exact p = 0.00195312; Holm p = 0.00976562
- deep_st_d vs graphgps: exact p = 0.00390625; Holm p = 0.00976562
- deep_st_d vs deep_physical_er_feature: exact p = 0.0488281; Holm p = 0.0488281
- deep_st_a vs deep_gat: exact p = 0.00195312; Holm p = 0.00976562
- deep_st_a vs st_d: exact p = 0.00195312; Holm p = 0.00976562
- deep_st_a vs graphgps: exact p = 0.00390625; Holm p = 0.0117188
- deep_st_a vs deep_physical_er_feature: exact p = 0.0839844; Holm p = 0.167969
- deep_st_a vs deep_local_gate: exact p = 0.193359; Holm p = 0.193359
- hybrid_learned_c vs deep_gat: exact p = 0.00195312; Holm p = 0.00976562
- hybrid_learned_c vs st_d: exact p = 0.00195312; Holm p = 0.00976562
- hybrid_learned_c vs graphgps: exact p = 0.00585938; Holm p = 0.0175781
- hybrid_learned_c vs deep_physical_er_feature: exact p = 0.431641; Holm p = 0.863281
- hybrid_learned_c vs deep_local_gate: exact p = 0.492188; Holm p = 0.863281

## PowerGraph IEEE24

- deep_st_d vs deep_gat: exact p = 0.00390625; Holm p = 0.0195312
- deep_st_d vs graphgps: exact p = 0.0644531; Holm p = 0.257812
- deep_st_d vs st_d: exact p = 0.138672; Holm p = 0.416016
- deep_st_d vs deep_physical_er_feature: exact p = 0.492188; Holm p = 0.984375
- deep_st_d vs deep_local_gate: exact p = 0.695312; Holm p = 0.984375
- hybrid_learned_c vs deep_gat: exact p = 0.0136719; Holm p = 0.0683594
- hybrid_learned_c vs graphgps: exact p = 0.193359; Holm p = 0.773438
- hybrid_learned_c vs deep_physical_er_feature: exact p = 0.193359; Holm p = 0.773438
- hybrid_learned_c vs deep_local_gate: exact p = 0.695312; Holm p = 1
- hybrid_learned_c vs st_d: exact p = 0.867188; Holm p = 1
