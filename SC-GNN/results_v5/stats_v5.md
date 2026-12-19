# V5 preregistered statistics

Exact two-sided paired Wilcoxon tests are reported. Holm adjustment is applied to the stated secondary families.

## Synthetic H1

H1 is supported only at n=24 and fails as a size-robust claim: D-ST succeeds in 10/10 seeds at n=24, 2/10 at n=40, and 0/10 at n=64. A-ST succeeds in 10/10, 10/10, and 8/10. Fixed-ER colour-blind leakage at n=24 is 86.04%.

### Case30

- Primary D-ST-8 vs Local-8: relative gap `(local-D)/local` = -4.4752%; exact paired p = 0.06250000.
- D-ST-8 vs GraphGPS-8: raw p = 0.06250000, secondary-family Holm p = 0.12500000.
- D-ST-8 vs Physical-ER feature-8: raw p = 0.06250000, secondary-family Holm p = 0.12500000.

### Case57

- Primary D-ST-8 vs Local-8: relative gap `(local-D)/local` = -2.7850%; exact paired p = 0.06250000.
- D-ST-8 vs GraphGPS-8: raw p = 0.06250000, secondary-family Holm p = 0.12500000.
- D-ST-8 vs Physical-ER feature-8: raw p = 0.31250000, secondary-family Holm p = 0.31250000.

### Case118

- Primary D-ST-8 vs Local-8: relative gap `(local-D)/local` = 0.5816%; exact paired p = 0.00195312.
- D-ST-8 vs GraphGPS-8: raw p = 0.02734375, secondary-family Holm p = 0.02734375.
- D-ST-8 vs Physical-ER feature-8: raw p = 0.00585938, secondary-family Holm p = 0.01171875.

### Case500

- Primary D-ST-8 vs Local-8: relative gap `(local-D)/local` = -1.1130%; exact paired p = 0.01367188.
- D-ST-8 vs GraphGPS-8: raw p = 0.00195312, secondary-family Holm p = 0.00390625.
- D-ST-8 vs Physical-ER feature-8: raw p = 0.01953125, secondary-family Holm p = 0.01953125.

## Topology shift

- OOD RMSE, D-ST-8 vs Local-8: p=0.00195312.
- OOD RMSE, D-ST-8 vs GraphGPS-8: p=0.00195312.
- Degradation ratio, D-ST-8 vs Local-8: p=0.00195312; D-ST has the larger (worse) mean ratio.
- Degradation ratio, D-ST-8 vs GraphGPS-8: p=0.00195312; D-ST has the smaller (better) mean ratio.

## Sample efficiency

- 1%: D-ST-8 vs Local-8 exact p=0.04882812; relative improvement=24.24%.
- 5%: D-ST-8 vs Local-8 exact p=0.00195312; relative improvement=28.22%.
- 20%: D-ST-8 vs Local-8 exact p=0.00195312; relative improvement=1.37%.
- 100%: D-ST-8 vs Local-8 exact p=0.00195312; relative improvement=0.58%.

H4 is supported at both preregistered fractions: p=0.048828 at 1% and p=0.001953 at 5%.

## Preregistered decision summary

- H1: not supported across the preregistered size sweep; only n=24 satisfies the learned D-ST success criterion.
- H2: not supported. D-ST beats Local-8 on Case118 but loses on Case30, Case57, and Case500; the relative advantage does not increase with grid size.
- H3: partially supported but the conjunction fails. D-ST has lower OOD RMSE than Local-8 and GraphGPS-8, but its degradation ratio is worse than Local-8.
- H4: supported. D-ST beats Local-8 at both 1% and 5% with exact paired p<0.05.
