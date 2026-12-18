# Four independent laws — attempt 1, screening failed

Astra. Registration 8b80d43. Run python experiments/independent4.py. No held-out seeds opened.
Screening took 4.58 s excluding process startup. Percentages average seed-level scores. The last two columns use the worst of four checkpoints per seed.

|arm|one-contact change|other three|ABC minimum|D minimum|joint|
|---|---:|---:|---:|---:|---:|
|GRU + activity-dependent write|100|94.44|100|100|2/6|
|GRU + extra lag inputs|33.07|69.70|65.89|64.58|0/6|

ABC and D use binary sign readout of the predicted bodily change. D is measured after repeated exposure, not as a one-shot novel object. The final changed target is independently balanced across 64 lanes per seed. Its one contact updates recurrent state and local writes. No optimizer step occurs before reading the result. All original labels were correct at the last checkpoint.

Post hoc audit of unchanged choices from screen.json and regenerated Gaussian vectors (seed + 1000000). 64 of 1152 wrong. 50, 11, 3, 0 errors at magnitude .25, .50, .75, 1. Mean absolute cosine to changed input .2628 for errors vs .1314 for correct responses. In 63/64 errors the pre-change label product times sensory inner product was positive, consistent with a reversal pushing the other score toward the wrong sign. This associates overlap and weak effects with interference; it does not isolate the GRU contribution.

Both arms have 7121 parameters, 114 state floats per lane including 64 for the fast weights and activity or two extra lags. Same computation including masked unused candidate operations, 585216 autograd saved bytes per 8-step batch counting aliases. This is budget parity, not a native latency comparison. The trial compares the full update with GRU, not with an unmodulated delta rule.

## Final attempt — passed the four-object assay

Registration 23cc35e. Run python experiments/independent4_final.py. Same 6 screening seeds, then 12 held-out seeds. 10.50 seconds through scoring. Archived control outputs match attempt 1 exactly on screening. Independently recounted final and checkpoint signs from stored predictions.

|held out|one-contact change|other three|ABC minimum|D minimum|
|---|---:|---:|---:|---:|
|activity-weighted inverse update|100|100|100|100|
|matched GRU|36.72|71.05|65.10|65.63|

6/6 screening, 12/12 held out, +40.38 pp mean of four scores, 12 strict wins, two-sided exact sign p=.00048828. Final changed signs 768/768, unchanged signs 2304/2304. D was repeatedly exposed. Four sampled checkpoints do not establish accuracy between checks.

The update uses an inverse weighted second moment via rank-one updates. The denominators 1+y² give smaller observed outcomes more influence. Full directional statistics and weighting were introduced together, so the effect of weighting alone is unknown. The matrix costs 4096 additional bytes per lane and scales quadratically with sensory width. Allocated state 4552 bytes per lane on each arm, 7121 trainable parameters, 585216 autograd saved bytes including aliases per batch. The control computes an unused matrix to match the graph. It cannot use that memory to improve its predictions. This is not a comparison to an enlarged GRU spending that budget on useful capacity. Only four fixed sensory vectors occupy 32 dimensions. No claim of open-ended retention.
