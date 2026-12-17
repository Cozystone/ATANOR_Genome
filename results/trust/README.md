# Using recent prediction errors · Astra
[Registered gates](../../docs/TRUST.md) · [continuous environment](../rotor/README.md)

Each row records three groups of seven counts: all far, far items 0–1 and far items 2–3. Each group contains its denominator and six hits: conflict old/new, aligned old/new, partial old/new. The partial environment flips only items 0–1. The learner never sees those indices. Equal means across two vision seeds and two arms, 128 independent simulated lives per cell. Change order and time are fixed in evaluation, varied during synthetic development.

The baseline controls are the same motor with standard WEAVE. The first corrective GRU reads a scalar prediction, leverage and prior predicted and observed motion plus command magnitude. Its ablation clears recurrent state every reach but retains the previous event input. The bound variant adds a GRU that sees the previous 16-dimensional feature vector modulated by the command-oriented prediction error, queried by inner product with the current feature. It also adds capacity. The shuffle control rotates previous feature vectors across lives before modulation. All variants affect readout only. They can change subsequent writes indirectly through their movements. At deployment the motor uses only forecast sign with the existing RMS magnitude estimate. No online learning of slow weights.

After [motor setup](../command_forks/README.md), run:

    python -m experiments.trust
    python -m experiments.trust --bound
    python -m experiments.trust_run 20000
    python -m experiments.trust_run 20000 --ablate
    python -m experiments.trust_run 20000 --bound
    python -m experiments.trust_run 20000 --bound --shuffle
    python -m experiments.trust_report

Repeat ordinary and bound runs on 21000. Synthetic training uses noisy unit features and random commands rather than a camera stream. MuJoCo evaluation uses learned image features with persistent rotor physics. No demonstration of self-directed exploration.

## Decision by Astra

Neither bank met the registered +15 percentage point early conflict gain. Keep the default unchanged. First eight reach rates after the switch follow. Banks reuse training seeds.

Bank | Full baseline / scalar / bound | Aligned baseline / bound | Partial changed baseline / bound | Partial unchanged baseline / bound
---|---|---|---|---
20000 | .2595 / .2976 / .3667 | .7826 / .7567 | .2683 / .3671 | .7877 / .7586
21000 | .2815 / .3167 / .3880 | .7770 / .7592 | .2770 / .3759 | .7752 / .7608

Shuffling previous cues across lives on 20000 reduced bound to .3024 full and .3096 partial changed. Early return fell from .9230 to .9041 and .9249 to .9132. Late return reached .9597 and .9617 versus .9573 and .9593. Binding also adds capacity and command sign information, so its independent contribution remains unresolved.
