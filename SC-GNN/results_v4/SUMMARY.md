# V4 experiment summary

All hypothesis criteria and model sets were preregistered before V4 execution. See [PREREGISTRATION.md](PREREGISTRATION.md).

## Same-color oracle n-sweep

Fixed depth L=4 and k=n/2. Values are five-seed test-accuracy means.

| n | Oracle local | Oracle ST | Qualifies (≤60%, ≥99%) |
|---:|---:|---:|:---:|
| 24 | 0.9952 | 1.0000 | no |
| 40 | 0.9796 | 1.0000 | no |
| 64 | 0.9772 | 1.0000 | no |
| 96 | 0.9716 | 1.0000 | no |
| 128 | 0.9636 | 0.9976 | no |
| 192 | 0.9416 | 0.9916 | no |
| 256 | 0.8228 | 0.9996 | no |

Preregistered selected n: None

## Same-color full controls

Not run: the preregistered oracle condition was not met at any size through n=256. This is a decision-rule outcome, not a missing experiment.

## OPFData Case14: depth-matched models

Primary metric: RMSE (lower is better). Runtime is the clean V4 synchronized benchmark.

| Model | Params | Mean ± 95% t-CI | Per-seed values | Clean s/epoch | Peak GPU MB |
|---|---:|---:|---|---:|---:|
| deep_local_gate | 92376 | 0.0115896 ± 2.55e-05 | 0.011618, 0.0115465, 0.0115644, 0.0115697, 0.0116586, 0.0116274, 0.011575, 0.0115784, 0.0115568, 0.0116017 | 0.989 | 489.3 |
| deep_gat | 109890 | 0.0126719 ± 0.000168 | 0.0126291, 0.0125523, 0.0128071, 0.0127136, 0.0124426, 0.0122511, 0.0127702, 0.01264, 0.0127838, 0.0131298 | 1.165 | 1045.2 |
| graphgps | 37250 | 0.0118303 ± 0.000118 | 0.0116134, 0.0119017, 0.0121672, 0.0117021, 0.0116837, 0.0117976, 0.0117256, 0.011843, 0.0118776, 0.0119912 | 1.004 | 211.7 |
| st_d | 21923 | 0.0150149 ± 0.000118 | 0.0147477, 0.0150234, 0.0151366, 0.0152152, 0.0152028, 0.014829, 0.0148219, 0.015076, 0.0151065, 0.0149898 | 1.032 | 184.9 |
| deep_physical_er_feature | 92712 | 0.0115951 ± 7.18e-05 | 0.011507, 0.0116577, 0.0116114, 0.0115589, 0.011594, 0.011547, 0.0115478, 0.0118524, 0.0115401, 0.0115345 | 1.047 | 495.5 |
| deep_st_d | 91873 | 0.0116639 ± 2.79e-05 | 0.0116187, 0.0116073, 0.0117064, 0.0116802, 0.0116592, 0.0116853, 0.0116518, 0.0117337, 0.0116619, 0.0116343 | 1.163 | 360.8 |
| deep_st_a | 91428 | 0.0116302 ± 4.64e-05 | 0.0116304, 0.0116755, 0.0116285, 0.0116182, 0.0116018, 0.0116189, 0.0115518, 0.0115747, 0.011613, 0.0117891 | 2.217 | 400.7 |
| hybrid_learned_c | 92873 | 0.011608 ± 5.24e-05 | 0.0115214, 0.0115697, 0.0115799, 0.0117661, 0.01164, 0.0116461, 0.0115821, 0.011537, 0.0115687, 0.011669 | 1.449 | 500.9 |

## PowerGraph IEEE24: depth-matched models

Primary metric: balanced accuracy (higher is better). Runtime is the clean V4 synchronized benchmark.

| Model | Params | Mean ± 95% t-CI | Per-seed values | Clean s/epoch | Peak GPU MB |
|---|---:|---:|---|---:|---:|
| deep_local_gate | 110921 | 0.988579 ± 0.00161 | 0.983743, 0.988964, 0.990119, 0.988362, 0.988091, 0.9904, 0.990993, 0.986926, 0.990973, 0.987217 | 8.882 | 177.5 |
| deep_gat | 121346 | 0.979416 ± 0.00639 | 0.991264, 0.980269, 0.980238, 0.98057, 0.982889, 0.974153, 0.984596, 0.980509, 0.982568, 0.957103 | 11.283 | 320.4 |
| graphgps | 42774 | 0.984605 ± 0.00378 | 0.980028, 0.987508, 0.988964, 0.990732, 0.973069, 0.98546, 0.980309, 0.986635, 0.987217, 0.986123 | 8.288 | 96.1 |
| st_d | 25859 | 0.986665 ± 0.00237 | 0.987539, 0.991856, 0.986665, 0.989838, 0.983201, 0.981173, 0.984356, 0.984637, 0.98782, 0.989567 | 8.361 | 92.4 |
| deep_physical_er_feature | 111321 | 0.98991 ± 0.00244 | 0.99042, 0.99272, 0.99041, 0.985771, 0.992449, 0.990983, 0.991264, 0.981955, 0.990983, 0.992148 | 9.115 | 179.1 |
| deep_st_d | 111187 | 0.988768 ± 0.00149 | 0.988091, 0.991304, 0.986946, 0.990712, 0.991274, 0.986655, 0.991284, 0.987207, 0.986956, 0.987247 | 9.759 | 141.7 |
| hybrid_learned_c | 111450 | 0.987746 ± 0.00328 | 0.992439, 0.987498, 0.988985, 0.986655, 0.98547, 0.994176, 0.982016, 0.979375, 0.991003, 0.989848 | 12.951 | 180.4 |

## Physical-proxy sensitivity

PowerGraph Physical-ER feature: unclipped 0.988821 ± 0.001614; clipped |x| >= 0.05 0.987710 ± 0.001464; absolute change 0.001111. The change is not larger than the larger 95% CI.

## Hypothesis decisions

- H1: not supported; no tested n through 256 met the preregistered oracle criterion.
- H2: not supported as a conjunction. On OPFData deep D-ST is significantly worse than deep local gate (Holm p=0.00977); on PowerGraph it is not significantly different from deep local or GraphGPS.
- H3: not supported. The hybrid is numerically worse than deep local on both tasks and has Holm p=0.863 (OPFData) and p=1 (PowerGraph).

## Deviations / unfinished work

- None detected by the summarizer.
- Protocol-level deviations are recorded separately in [deviations.md](deviations.md).
