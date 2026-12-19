# V12: ZINC results

Lower MAE is better. Validation selects checkpoints; no test-based tuning.
Our GPS/GINE implementations are not exact reproductions of published optimized protocols.

| Model | Seeds | MAE ± 95% t CI | Params | s/train epoch | Peak MB | Per-seed MAE |
|---|---|---|---|---|---|---|
| rd_local | 1 | 9.33181 ± nan | 493403 | 0.052 | 239 | 62:9.33181 |
| spd_local | 1 | 5.59415 ± nan | 493403 | 0.063 | 239 | 62:5.59415 |
| rd | 1 | 120.22827 ± nan | 481573 | 0.038 | 171 | 62:120.22827 |
| gine_rwse | 1 | 3.36140 ± nan | 479601 | 0.030 | 114 | 62:3.36140 |
| gps_rwse | 1 | 36.69461 ± nan | 495053 | 0.081 | 146 | 62:36.69461 |

## primary: hybrid minus control

| Control | Pairs | Difference | p | Holm p | Win |
|---|---|---|---|---|---|
| spd_local | 1 | 3.737661838531494 | None | None | False |
| rd | 1 | -110.89645767211914 | None | None | False |

## secondary: hybrid minus control

| Control | Pairs | Difference | p | Holm p | Win |
|---|---|---|---|---|---|
| gine_rwse | 1 | 5.970416307449341 | None | None | False |
| gps_rwse | 1 | -27.362796783447266 | None | None | False |

Completed 5/5. Missing: 0.
Failures: {}

Historical context only: GPS 0.070±0.004; GRIT 0.059±0.002 (published mean±SD, not CIs).
Source: https://proceedings.mlr.press/v202/ma23c/ma23c.pdf
These are not paired comparisons or a claim about the current state of the art.
