# V12: ZINC results

Lower MAE is better. Validation selects checkpoints; no test-based tuning.
Our GPS/GINE implementations are not exact reproductions of published optimized protocols.

| Model | Seeds | MAE ± 95% t CI | Params | s/train epoch | Peak MB | Per-seed MAE |
|---|---|---|---|---|---|---|
| rd_local | 10 | 0.13680 ± 0.00955 | 493403 | 4.332 | 453 | 62:0.13733, 63:0.15445, 64:0.13458, 65:0.13859, 66:0.12773, 67:0.13399, 68:0.12923, 69:0.16195, 70:0.11440, 71:0.13573 |
| spd_local | 10 | 0.18262 ± 0.00897 | 493403 | 4.359 | 453 | 62:0.17089, 63:0.19175, 64:0.17188, 65:0.18165, 66:0.17364, 67:0.19150, 68:0.18347, 69:0.19623, 70:0.20170, 71:0.16345 |
| rd | 10 | 0.08760 ± 0.00415 | 481573 | 2.768 | 310 | 62:0.08391, 63:0.08125, 64:0.08493, 65:0.08991, 66:0.08413, 67:0.09034, 68:0.09937, 69:0.08525, 70:0.08250, 71:0.09440 |
| gine_rwse | 10 | 0.10137 ± 0.00270 | 479601 | 2.638 | 184 | 62:0.10387, 63:0.09674, 64:0.10788, 65:0.10562, 66:0.10086, 67:0.10167, 68:0.09766, 69:0.09915, 70:0.09715, 71:0.10311 |
| gps_rwse | 10 | 0.11779 ± 0.00425 | 495053 | 5.757 | 257 | 62:0.11541, 63:0.11556, 64:0.11193, 65:0.11439, 66:0.11541, 67:0.11390, 68:0.11289, 69:0.12646, 70:0.12387, 71:0.12802 |

## primary: hybrid minus control

| Control | Pairs | Difference | p | Holm p | Win |
|---|---|---|---|---|---|
| spd_local | 10 | -0.04581740875244142 | 0.001953125 | 0.00390625 | True |
| rd | 10 | 0.04920065765380857 | 0.001953125 | 0.00390625 | False |

## secondary: hybrid minus control

| Control | Pairs | Difference | p | Holm p | Win |
|---|---|---|---|---|---|
| gine_rwse | 10 | 0.03542703475952147 | 0.001953125 | 0.00390625 | False |
| gps_rwse | 10 | 0.01901320800781249 | 0.005859375 | 0.005859375 | False |

Completed 50/50. Missing: 0.
Failures: {}

Historical context only: GPS 0.070±0.004; GRIT 0.059±0.002 (published mean±SD, not CIs).
Source: https://proceedings.mlr.press/v202/ma23c/ma23c.pdf
These are not paired comparisons or a claim about the current state of the art.
