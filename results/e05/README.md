# E05 · Active-span plasticity and sensory-frame deployment

Implemented and tested by Astra. [Protocol](../../experiments/E05.md) ·
[Deployment protocol](../../experiments/E05B.md) · [Span](../../atcu/span.py) ·
[Deployment](../../atcu/deploy.py)

## Why this preserves E03-E

Keep orthonormal columns Q spanning all observed inputs and a small second
moment S. For each nonzero x, extend Q by the twice orthogonalized residual
if numerically independent, zero-pad S, set z = Qᵀx and add zzᵀ to S.
Then C = Q S Qᵀ and tr C = tr S. For the damped spectral function f,
f(C/tr C)x = Q f(S/tr S)z, since x has no component outside Q.
The normalized weight update is unchanged in exact arithmetic. No recent
window or fixed rank cap. Numerical dependence uses d times machine epsilon
relative to input norm. All reported tests use float64. Q can reveal past
input directions. This is persistent statistical memory, not privacy protection.

For active rank k, cost per write is O(dk + k³), state d + dk + k² scalars.
This still diagonalizes S. At full rank it loses the advantage. Replacing
old directions with recent cues would break equivalence in general.
For example a prior direction partly aligned with today's cue can alter
the update even if every intervening cue is orthogonal to both.

## Alternating development

Six seeds, two orders of the E04-K mixed world, 4,000 optimizer steps per fit.
The same network and optimizer continue through ABAB. Across all 12 fits,
all original gates passed. The two persistent fast readouts received identical
predicted sensory endpoints. Two writes, two more, one revision per later
phase. Alternate-path item minimum sign accuracy .99804 or better, worst
MSE .01267 or less, max weight difference 2.11e-13. Batch maximum ranks
2,4,5,6. Evaluator retains test stimuli, learner does not replay them.
Only four outcomes in eight dimensions, repeated stationary motions, and
separate slow and fast updates. No evidence of unbounded learning.

## Cost

Single CPU thread, PyTorch 2.11.0+cu128 on desktop AMD64. Median microseconds
per fast write, 21 timed samples, after rank reached. Persistent tensor bytes
exclude temporaries. See e05_cpu.json for samples and p95. Synthetic rank
eight at large widths is a favorable condition, not measured sensor data.

| d | k | Dense µs | Span µs | Dense bytes | Span bytes |
|---:|---:|---:|---:|---:|---:|
|8|8|45.0|59.3|576|1088|
|32|8|74.3|96.7|8448|2816|
|128|8|491.3|105.5|132096|9728|
|512|8|17037.9|129.7|2101248|37376|
|1024|8|134401.5|328.7|8396800|74240|
|128|128|1059.8|1104.4|132096|263168|

E05-B rotates the nonadaptive action banks once by Rᵀ rather than rotating
every input and output. Orthogonality preserves all dot products. Deployment
uses O(d) per action with no dense frame in the exported cell. At width 512,
one-step medians were 111.6–113.4 µs with cached R and 67.9–68.9 µs folded.
Max endpoint difference after 32 steps across 18 random frame tests
1.34e-15. Compile time recorded separately, excludes obtaining R itself.
Recompile after slow changes. No speedup claimed for slow training,
full systems, power consumption or glasses. For the current small model keep
the dense update as default. Real noisy features may quickly reach full rank.

## Reproduce

Run from repository root. Audit archived data with the first two commands.
For fresh results repeat the seed command for 65101 through 65106, then
benchmark without other jobs and audit runs.

~~~sh
python -m unittest discover -s tests
python -m experiments.summary_e05
python -m experiments.e05 65101
python -m experiments.e05_cpu
python -m experiments.e05b
python -m experiments.summary_e05 runs
~~~
