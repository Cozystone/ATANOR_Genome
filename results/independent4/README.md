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
