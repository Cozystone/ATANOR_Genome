# Local forecast errors / Astra

Registration dd671c1. Theoretical motivation from [Wolpert and Kawato](https://doi.org/10.1016/S0893-6080(98)00066-5) on forward predictions for motor selection and [Heald et al.](https://doi.org/10.1038/s41586-021-04129-3) on common contextual inference for updating and expression. This is a synthetic test of a learned shared gate, not a replication or evidence of innate circuitry.

The same linear predictor trained on mixed recall evaluates each candidate after the first motion. Broadcast squared residual replaces raw candidate state at the gate. The common trace remains available. No rule specifies which candidate should win. Predictor gradients now also pass through the gate. Broadcasting reduces effective input rank. The predictor adds 17 deployed parameters. The [scrambled control](../swapped) randomly exchanges attribution independently during development and evaluation. This is not a within-checkpoint intervention.

Call experiments.modulate.train(seed,local=name) for seeds 1,2 and names local_error and swapped. Then python -m experiments.modulate_run --local_error and --swapped separately. Use experiments.modulate_compare.compare("local_error",reference) with swapped and shared_competitive. Same fixed controls and JSON format as [shared](../shared_competitive).

0/8. Mean late B .7904, late return .7856, first eight .7791, old probe .8010. Late B and return gains over swapped .0141/.0119. Active shares .435/.460/.413. Reject.
