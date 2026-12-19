# V6 two-day follow-up results

All 468 planned model/seed records completed without runtime errors.

## Case118 nested low-data audit

| Budget | Fraction | Local RMSE | Physical RMSE | GraphGPS RMSE | D-ST RMSE | R-ST RMSE | D/L p | R/L p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| epoch | 1% | 0.038645 ± 0.017412 | 0.040424 ± 0.016925 | 0.043845 ± 0.017090 | 0.030167 ± 0.001138 | 0.028797 ± 0.000400 | 0.10546875 | 0.00585938 |
| epoch | 5% | 0.039906 ± 0.017618 | 0.050627 ± 0.022057 | 0.043831 ± 0.017349 | 0.029594 ± 0.001190 | 0.028354 ± 0.000366 | 0.03710938 | 0.00976562 |
| epoch | 20% | 0.024838 ± 0.000121 | 0.024884 ± 0.000303 | 0.024837 ± 0.000139 | 0.024553 ± 0.000072 | 0.024572 ± 0.000069 | 0.00390625 | 0.00195312 |
| step | 1% | 0.025050 ± 0.000213 | 0.025189 ± 0.000348 | 0.025118 ± 0.000169 | 0.024812 ± 0.000164 | 0.024763 ± 0.000112 | 0.01953125 | 0.00390625 |
| step | 5% | 0.024962 ± 0.000210 | 0.033362 ± 0.018903 | 0.024836 ± 0.000134 | 0.024559 ± 0.000067 | 0.024576 ± 0.000076 | 0.00390625 | 0.00195312 |
| step | 20% | 0.024838 ± 0.000121 | 0.024884 ± 0.000303 | 0.024837 ± 0.000139 | 0.024553 ± 0.000072 | 0.024572 ± 0.000069 | 0.00390625 | 0.00195312 |

V6 H1 fails its strict conjunction because epoch-matched D-ST vs Local at 1% has p=0.105469. D-ST is significant at 5% and under both step-matched fractions. R-ST beats Local at 1% and 5% under both budgets.

## PowerGraph IEEE24 nested low-data replication

| Fraction | Local balanced acc. | Physical | GraphGPS | D-ST | R-ST | D/L p | R/L p |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 0.782442 ± 0.020718 | 0.731560 ± 0.070242 | 0.792899 ± 0.041010 | 0.758363 ± 0.020114 | 0.753119 ± 0.017900 | 0.06445312 | 0.01953125 |
| 5% | 0.916361 ± 0.009290 | 0.919872 ± 0.007732 | 0.913010 ± 0.014538 | 0.907416 ± 0.011675 | 0.916431 ± 0.006403 | 0.27539062 | 0.92187500 |
| 20% | 0.966436 ± 0.004535 | 0.969105 ± 0.005114 | 0.967061 ± 0.006587 | 0.962814 ± 0.003049 | 0.963981 ± 0.004347 | 0.49218750 | 0.62500000 |

V6 H2 is not supported. Neither spanning variant beats Local at both 1% and 5%; at 1%, R-ST is significantly worse after two-comparison Holm correction.

## Cycle optimization diagnostic

| n | A-ST accuracy | D-ST accuracy | R-ST accuracy | Factorizations A/D/R |
|---:|---:|---:|---:|---:|
| 40 | 1.0000 ± 0.0000 | 0.7940 ± 0.0000 | 0.8627 ± 0.2954 | 4/1/2 |
| 64 | 0.5093 ± 0.0448 | 0.5953 ± 0.3721 | 0.5973 ± 0.3684 | 4/1/2 |

R-ST improves over D-ST at n=40 but only ties it at n=64. Its second refresh often retains a near-unit decoy/real ratio, identifying optimization—not expressivity—as the remaining failure.
