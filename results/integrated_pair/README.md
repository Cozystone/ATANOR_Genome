# Integrated attempt 1 — screening failed, held-out seeds unopened

Registration 6e1f7d3. Run python experiments/integrated_pair.py. Six paired seeds in 25.87 seconds. Each stream keeps one h, F and P. A single observed bodily change trains the two-action predictor and drives the protected write. Interventions are offline forks. Survival selects the second action after a random first one.

|Arm|First rank|Second rank|Survival|Reversal|Others|ABC min|D min|
|---|---:|---:|---:|---:|---:|---:|---:|
|Integrated|99.93|99.87|100|1.82|98.83|63.63|64.58|
|Last-state GRU|49.61|50|65.10|50|50|50|50|

Coin survival 68.75%. Joint 0/6. GRU gets matched masked computations and allocated storage, not extra useful trainable capacity. Saved tensor bytes matched on every paired training batch including aliases.

Diagnostic only: python experiments/integrated_pair_audit.py reproduced all six original integrated records exactly and logged the flip contact. Holding the query fixed gives new prediction minus old = q² times error, max discrepancy 2.58e-7. Mean absolute q .1673, mean correction fraction .0308, max .1081. Correct signs for this fixed query 5/192 before and 5/192 after. Reversal in the table uses four subsequent action forks with evolving recurrent input, a different denominator. High ranking accuracy does not imply a calibrated multiplicative write. Also, five seeds missed early ABC and D minima; the flip audit alone does not explain those misses.
