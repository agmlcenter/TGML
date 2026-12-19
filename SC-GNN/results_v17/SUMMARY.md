# V17 conductance diagnostics

Mean over ten saved V11 seeds on the first 32 validation graphs. Gradients are with respect to pre-clipping conductance logits under normalized MAE.

|Task|Layer|Gradient L2|Gradient RMS|Median conductance|
|---|---:|---:|---:|---:|
|cycle3|1|0.034155|0.0011261|623.68|
|cycle3|2|0.018442|0.000608|1262|
|cycle3|3|0.0036276|0.0001196|896.7|
|cycle3|4|0.0057262|0.00018879|651.58|
|cycle3|5|0.0093614|0.00030864|1247.8|
|cycle4|1|0.049439|0.0016299|562.7|
|cycle4|2|0.013591|0.00044809|1122.7|
|cycle4|3|0.0048361|0.00015944|1169.9|
|cycle4|4|0.0026279|8.664e-05|1680.4|
|cycle4|5|0.0078294|0.00025813|617.2|
|cycle6|1|0.0075204|0.00024794|769.69|
|cycle6|2|0.0017716|5.8408e-05|913.57|
|cycle6|3|0.0019569|6.4516e-05|1320.1|
|cycle6|4|0.00067448|2.2237e-05|1230.1|
|cycle6|5|8.7034e-05|2.8694e-06|1109.6|
|clique4|1|0.010416|0.00034341|1008.3|
|clique4|2|0.0062941|0.00020751|980.28|
|clique4|3|0.0011283|3.72e-05|1374.5|
|clique4|4|0.001377|4.5398e-05|1597.1|
|clique4|5|0.0028592|9.4265e-05|649.13|

Figure 1 shows final-layer edges on the first connected validation example with both a cycle and a bridge in each sample. Width and color use a shared log scale for each before/after pair. The ZINC fit is illustrative. Gradient magnitudes alone cannot establish optimization instability.
