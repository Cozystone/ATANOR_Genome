# Integrated attempt 1 — screening failed, held-out seeds unopened

Registration 6e1f7d3. Run python experiments/integrated_pair.py. Six paired seeds in 25.87 seconds. Each stream keeps one h, F and P. A single observed bodily change trains the two-action predictor and drives the protected write. Interventions are offline forks. Survival selects the second action after a random first one.

|Arm|First rank|Second rank|Survival|Reversal|Others|ABC min|D min|
|---|---:|---:|---:|---:|---:|---:|---:|
|Integrated|99.93|99.87|100|1.82|98.83|63.63|64.58|
|Last-state GRU|49.61|50|65.10|50|50|50|50|

Coin survival 68.75%. Joint 0/6. GRU gets matched masked computations and allocated storage, not extra useful trainable capacity. Saved tensor bytes matched on every paired training batch including aliases.

Diagnostic only: python experiments/integrated_pair_audit.py reproduced all six original integrated records exactly and logged the flip contact. Holding the query fixed gives new prediction minus old = q² times error, max discrepancy 2.58e-7. Mean absolute q .1673, mean correction fraction .0308, max .1081. Correct signs for this fixed query 5/192 before and 5/192 after. Reversal in the table uses four subsequent action forks with evolving recurrent input, a different denominator. High ranking accuracy does not imply a calibrated multiplicative write. Also, five seeds missed early ABC and D minima; the flip audit alone does not explain those misses.

## Final integration, attempt 2/2 (80ab1bd)

Run `python experiments/integrated_pair_final.py`. Screen 6/6, held-out seeds 122001–122012 passed 12/12. Total 124.01 s. Raw final_screen.json and final_heldout.json.

| Held-out % | action 1 | action 2 | survival | reversal | other | ABC min | D min |
|---|---|---|---|---|---|---|---|
| Integrated |100|100|100|100|100|100|100|
| GRU |49.87|50.00|62.76|50|50|50|50|

Coin survival 66.41%. Equal-weight mean gap +48.20 pp, 12 paired wins, two-sided sign p=0.00048828. Fixed-trace write residual at most 4.18e-7. Fresh probe after one contact also passed. Both interventions changed together, so individual contributions to convergence remain unresolved.

Both use 1089 trainable parameters, BPTT 8 contacts, 4224 bytes per lane for F/P and matching summed autograd saved tensor bytes per update (aliases included, no peak memory measurement). The GRU incurs masked auxiliary work but only reads its final hidden state. This comparison does not establish superiority over a GRU reallocating those resources. Binary polarity and paired contacts favor this design. Survival and reversal probes branch from the same trained state.
