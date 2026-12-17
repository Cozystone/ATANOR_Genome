# Development without a calibration pulse · Astra

[Registration](../../docs/NO_CALIBRATION.md) · [previous motor](../terminal/README.md) · [count format](../picture/README.md)

| Motor / appearance development | bank | selected far | first return | matched far | motor | viewing |
|---|---:|---:|---:|---:|---|---|
| causal / previous | 7000 | .8891 | .9407 | .8843 | pass | fail |
| causal / previous | 8000 | .8893 | .9693 | .8837 | pass | fail |
| causal / previous | 9000 | .8917 | .9540 | .8858 | pass | fail |
| causal / random commands | 9000 | .8766 | .9338 | .8702 | pass | fail |
| causal / random commands | 10000 | .8750 | .9343 | .8693 | pass | fail |

Two trained seeds and two simulated arms. Each cell averages over 128 lives of 192 reaches. First return is one trial per life, far goals only. Bank 10000 shifted motor image .1810, always single .8564, always two .8811, logical images 1.514. Additional viewing did not clear the matched margin. Same weights across banks. Separate measured-drive diagnostic in upper is never used in the scored stream.

The first three rows retrain the full motor from random initialization with 16-trial stable development blocks. The first prediction starts at zero. Later ones use scalar least squares on ordinary first commands and sensed motion. Last two rows retain that motor and retrain the matching eye and observation reader on random executed commands instead of unit pulse examples. No old learned checkpoint is needed for those rows. The training schedule also changed, so this is a feasibility test.

Important limits: no noise in the actuator response, so a single nonzero action reveals the exact drive through division. The estimator, block boundaries, paired textures, three action stages and reward-free contact prediction objective are supplied. Reader training uses batches of generated features. No evidence for lifelong neural plasticity, learned calibration under nonlinear motion, or autonomous physical exploration. MuJoCo-derived simulated dynamics, synthetic pictures, fixed slow weights during evaluation, recentered arm per reach.

## Reproduce on CUDA

    python -m experiments.picture_touch --causal
    python -m experiments.terminal --causal
    python -m experiments.terminal --causal --extend
    python -m experiments.free_eye
    python -m experiments.terminal_run free 9000
    python -m experiments.terminal_run free 10000
    python -m experiments.picture_report results/no_calibration/fe10000.jsonl

The evaluation commands print the fe files to stdout. The nc comparisons use causal instead of free with 7000, 8000 and 9000 and require the previous scale eye and selective reader checkpoints. Files under runs are local.
