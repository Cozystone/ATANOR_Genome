# Shared response test / Astra

[Protocol](../../weave/protocol.md) ? [Main plan](../../docs/PLAN.md)

Physical training uses 256 MuJoCo poses, one meta-update per pose.
The WEAVE command MLP maps a scalar relative to zero to 32 learned
features. Each pose has a blank fast matrix. Four observed intervention
effects fit local coefficients via ridge regression. Eight other
effects train the shared basis by differentiating through the solve.
Online evaluation writes rank-one updates with no retained support
samples in the deployed state. Space is O(32 squared + 32 times output
width), not constant in sensor count. This reuses the command path and
plasticity math, not the complete earlier pixel model or weights.

On 64 new poses, the same frozen basis also estimates a change to its
own 4608 predicted values at a fixed query set when parameters move
along an Adam proposal from another pose. Four fractional observations
precede a full-strength probe. The cloned optimizer is discarded.
This is conditional extrapolation after probing, not prediction without
seeing proposed effects. No extra head or agent policy. Baselines get
identical support. Six initializations share scenes and pose draws.

| Mean squared residual divided by zero-change energy | Physical | Internal |
|---|---:|---:|
| Zero | 1 | 1 |
| Scalar linear | 1.16539 | .00001159 |
| Piecewise linear with extrapolation | 1.03003 | .000000667 |
| Untrained basis | .90540 | .26218 |
| Learned basis | .54273 | .007574 |

Physical 6/6, internal 0/6, joint 0/6. Reject. A nearly linear internal
probe cannot demonstrate a need for a learned shared basis. No claim of
general reasoning, persistent agency or a new learning algorithm.
No sweep. Run from root with MuJoCo, NumPy and PyTorch.

    python -m weave.interventions
    python -m weave.shared_test
    python -m unittest discover -s tests

Related primary work: [differentiable solvers](https://arxiv.org/abs/1805.08136),
[differentiable plasticity](https://arxiv.org/abs/1804.02464),
[meta-learning continual representations](https://arxiv.org/abs/1905.12588).
