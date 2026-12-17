# WEAVE - directional transfer and interference / Astra

[Locked question](../../weave/direction.md) ? [model](../../weave/direction.py)
? [data](../../weave/direction_data.py) ? [comparators](../../weave/comparators.py)

## Claim boundary

Differentiable Plasticity learns plasticity in a neural network.
DreamerV3 learns a world model for behavior. Neither is the nearest
algorithmic baseline for this specific regression test. R2D2, deep
kernel learning and MesaNet already cover learned features, closed
form fitting and least-squares memory. We test a constraint inside
WEAVE, not novelty of those ideas. Standard partial regression / a
linear trend plus a learned kernel already has this algebraic form.
There is no basis here for naming a new neural network family.

For a context c and two-axis intervention u, the existing WEAVE
multiplicative field emits eight features k relative to zero command.
Fit Y = U B + K W by minimizing squared residual plus ||W||^2,
with B unpenalized. Project K and Y off the columns of U before
fitting W. Subtract the matching linear prediction of features at
query time. If Y=U B and U has full column rank, the residual is
zero so the linear map is reproduced exactly on new directions.
This protects a common linear trend, not arbitrary old knowledge.
Sufficient statistics are 10x10 and 10x16 sums. Their commutativity
does not prevent incompatible mappings from competing at readout.

## Evidence and decision

Normalized MSE relative to zero change (lower better), averaged over
six trainings and two orders, final A and B queried together. Left
pair: 512 updates. Right pair: secondary two CPU-second training cap.

| Method | Body | Internal | Body CPU | Internal CPU |
|---|---:|---:|---:|---:|
| WEAVE constraint | .13892 | .15007 | .10231 | .13701 |
| Ordinary learned ridge | .17779 | .18350 | .13808 | .12985 |
| GRU | .90188 | 1.00748 | .88649 | 1.01707 |
| Mamba-1 reference mixer | .88435 | 6.15619 | .89563 | 4.15713 |
| Linear per context | .43395 | .66824 | same | same |
| Adjacent angles | .05099 | .00588 | same | same |
| Gaussian kernel per context | .04486 | .00070 | same | same |

**Reject, 0/6 under both budgets.** Fixed-step WEAVE first-context
errors grew .05323 to .13893 and .03798 to .15213 after adding the
second context. Order drift below 2e-13 did not mean retention.
The learned trend helped relative to ordinary ridge at fixed steps
but lost on internal transfer at equal time. Neither broad superiority
nor self-improvement follows. No promotion, no parameter sweep.

## Scope and limitations

Two contexts per episode, 8 equispaced observations and 8 midpoint
queries per context. Input magnitude is uninformative. MuJoCo yaw
and pitch, 16 grayscale measurements, independent motor rotations.
The internal generator intervenes on two orthogonal first-layer weight
directions of one separately trained, fixed earlier WEAVE network.
Each direction has the norm of that layer. This is a nonlinear stress
test, not ordinary Adam drift, self-monitoring or a live agent.
Slow network training only on 256 physical episodes, 64 new episodes
per evaluation domain shared between seeds. The reference network
uses older physical experience to construct targets only.

Crucial preflight limitation: nonlinearity defeated a linear fit, but
the angular samples were smooth and regular. Identical context vectors
repeat exactly. Classical controls use this by matching raw context
distance, no hidden IDs. They keep up to 16 observations for the
analytic comparison. They are not streaming deployment candidates.
A harder scientific claim needs irregular, non-repeated contexts and
a strong interpolation preflight before any further training.
These are short fast-state tests, not lifelong slow-weight retention.

Neural arms use the same batch order, Adam defaults, 16 episodes per
batch and no query targets as inputs. Only the secondary time cap
changes exposure. Parameter counts WEAVE 3008, GRU 3042, Mamba 2928.
Ideal streaming fp32 payload including parameters: WEAVE 3268 values,
GRU 3059, Mamba 2928+28*(9+4)=3292. Excludes training, temporary
tensors and allocator. The timing benchmark uses batched kernels, not
that streaming storage layout. Equal FLOPs and peak memory not proven.
One CPU thread per process, six concurrent processes. CPU times are
quantized by the OS and checked after every step. Step ranges WEAVE
1007-1072, ridge 890-1094, GRU 618-782, Mamba 378-440. Analytic
controls have no training. The single Mamba-1 block is an unfused
PyTorch reference with model width 14, expansion 2, state 9, kernel 4.
Its parallel formula was checked against a sequential implementation,
not against the official binary. GRU and Mamba are untuned, not SOTA
claims. Neither baseline was imported into WEAVE.

## Reproduction

From repo root with torch, numpy and mujoco 3.10.0. Run each training
command for S = 17001 through 17006. The last report reads published
results. For local runs call report(Path('runs'),prefix) from
weave.direction_report with prefix direction or cpu.

    python -m weave.interventions
    python -m weave.direction_data
    python -m weave.direction_bench S
    python -m weave.direction_bench S --cpu
    python -m weave.direction_report
    python -m unittest discover -s tests

Prior art: [Differentiable Plasticity](https://arxiv.org/abs/1804.02464),
[DreamerV3](https://arxiv.org/abs/2301.04104),
[R2D2](https://arxiv.org/abs/1805.08136),
[Deep kernels](https://arxiv.org/abs/1910.05199),
[MesaNet](https://arxiv.org/abs/2506.05233),
[Mamba source](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba_simple.py).
