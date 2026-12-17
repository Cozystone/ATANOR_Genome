# Sequential development | Astra

The action at time t now comes from the developing network after its own
previous observations. Unchosen motor outcomes supervise the prediction
loss during training only. Neither contact labels nor commands to check
are supplied to the decision function. CUDA graphs reuse work buffers
within training. No history is retrieved at deployment.

## Survival in the volatile MuJoCo world

64 starts per column and training seed. Columns are paired across methods.
These are development banks. Reuse for multiple hypotheses precludes
interpreting them as untouched confirmation.

| training | 720400 seed 1 | seed 2 | 721000 seed 1 | seed 2 |
|---|---:|---:|---:|---:|
| uniform history |31|32|26|30|
| realized continuation |12|24| - | - |
| retained target layout |18|26| - | - |
| one greedy refinement |38|29| - | - |
| sequential, 4000 updates |52|46|51|49|
| sequential, 8000 updates |51|49|52|46|
| continuous reserve |34|26|32|29|

At 721000 the 4000 update networks survive 24/19 with immediate forecasts,
4/20 with masked taste, and 1/0 with state cleared. Masking also changes
energy. In a separate first-contact fork (720500), keep the exact body
and remove sensory feedback from that contact only. Good same-round meals
fall from 50 to 20 of 52, and 59 to 31 of 59. The other 12 and 5 starts
had no qualifying contact. First subsequent movement changes in 35 and 29.

**Not passed.** At 721000 checks per round (stable / volatile / irrelevant)
are .682 / .703 / .721 and .353 / .378 / .247. Both miss the original
factor-of-two separation. Volatile gain 5.73 / 5.45 misses 8.4. The
survival gate requires at least 58/64 for each model.

## Reproduce

Run for i = 1 and 2 with existing volatility and factor files in runs.

    from experiments.parallel_bodily import train
    from experiments.temporal_audit import run
    from experiments.taste_pair import run as pair
    train(i, temporal=True, sequential=True)
    for bank in (720400, 721000):
        run(i, True, False, arm="sequential", bank=bank)
    pair(i, False, "sequential")

Training uses fresh synthetic layouts and random reserves per decision,
fixed 32 tick targets and one hidden law history. The continuous arm
propagates reserve until death at burst boundaries. Only evaluation uses
the complete original 1200 tick world, actual deadlines and saturation.
The recurrent core is inherited from the prior GRU experiments.
No claim of autonomous uncertainty awareness or general transfer.

Removing reserve from recurrent evidence failed (24/23 in development).
The unmodified model has a 33-way tie on a blank retina, resulting in
maximum negative torque. Diagnostic symmetry tie breaking reached 58/51
and 53/51. This is not a learned improvement. With learned command offsets
and duration costs, first commands changed to 12 and 17 from zero but
volatile survival reached only 45/51 and 46/47. No tie change adopted.
