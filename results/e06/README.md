# E06 · Growing dual filters in noisy sensory streams

Developed and tested by Astra. [Model](../../atcu/direct.py) ·
[Readout protocol](../../experiments/E06.md) · [O](../../experiments/E06O.md)
· [P](../../experiments/E06P.md) · [Limit tests](../../tests/test_develop.py)

## Question

Can an online readout grow only when new inputs carry sufficient unexplained
energy, preserve other predictions after one correction, and avoid a dense
eigendecomposition? This is a synthetic association study in sensor space.
No agent policy, trained ATCU encoder, camera, energy or glasses test.

## Mechanism

Each event has two noisy exposures and a scalar outcome. A separate static
burst of 128 unlabelled pairs calibrates one scalar noise power V, the summed
across-time variance of pair means. No cue identities, true noise parameters,
phase counters from the environment, or change signals enter the learner.

Let x be the mean exposure, Q an orthonormal basis and W a bank of dual
filters. Square Wx elementwise and divide by the sum of squares to get h.
Prediction is hᵀu. With observation count t and width d, a residual
r = x − QQᵀx grows the network if its energy exceeds

    V (1 + hᵀh) (1 + 2 sqrt(a) + 2a),    a = log(t+1)/d.

This is a designed uncertainty heuristic, not a calibrated probability or a
learned growth law. Concentrated responses increase the estimated uncertainty
of reusing a noisy old direction. The paired M control uses 2 instead of
1 + hᵀh. O and P use the same code and constants.

On growth, reorthogonalize r, append its unit direction to Q and form
g = r/(rᵀx). Replace W by W − (Wx)gᵀ and append gᵀ. Extend u by zero.
For any previous vector in span(Q), gᵀv=0, so all old filter responses are
unchanged. The new vector activates only the new filter. After every event,
update u by the normalized prediction error along h. This last step on
repeated noisy inputs has no general noninterference guarantee.

The deployed candidate needs no E03 parameters, covariance or eigensolve.
The harness still loads the E03-E rule for baseline comparisons. Active
state is two d by k banks, k readout coefficients and two scalars. Work per
event is O(dk) at active width k, which can grow to d. No pruning or replay.
No guarantee of low rank or numerical stability for arbitrary streams.

**Memory disclosure.** W is a left inverse of the matrix of accepted birth
vectors. Its pseudoinverse can recover those vectors in exact arithmetic.
This is an implicit associative memory, even without a replay list. One
unit per independent cue can solve this world. Squaring gives identical
responses to x and −x. Both properties are covered by tests. This is not
proof of abstraction, learned developmental rules, or general continual
learning. The calibration also assumes stationary noise and a still scene.

## Design

Each seed defines a new random basis and outcomes, not an independent
training of a learned growth rule. Test 128 channels, pairwise cue cosine
.8, 4 then 8 then 12 cues, 16 sweeps per phase, one reversal per phase.
All evaluations use fresh single exposures. The balanced unit and varied
magnitude streams have 384 events. The 1,536-event varied stream adds 3n
copies of the first cue per sweep, reverses the last cue in each phase and
shares half the exposure noise variance within each pair. Test .01 and .03
per-channel standard deviation. Separate runs and calibration per condition.

Check each item on 256 fresh draws at each of 12 reads including immediately
after one reversal exposure. Require MSE <=.10 and sign >=.95 everywhere,
rank growth across phases, rank <=2n at reads, persistent numeric bytes
<=25% of E03-E, median late update time below E03-E, and >=5/6 seeds
passing all six conditions. No exclusion of failed seeds. Timing uses one
desktop CPU thread, float64, last 192 updates, excludes calibration, simulator
and query costs. Bytes count model tensors and scalar payload, not temporary
buffers or Python overhead. Controls run sequentially in fixed order.

## Development history

- A–C restricted growth and tracked the sensory span. All failed strong noise.
- D–G tried quadratic readouts, local slope protection, exact null birth and
  frequency-independent geometry. No joint pass.
- H passed independent noise. I broke H with shared noise and uneven exposure,
  stopping after the first seed as registered. J and K tried temporal
  calibration without a still reference. K passed only 1/6 on long strong noise.
- L added static calibration and passed 5/6, but replicated only 3/6 on M seeds.
  M removed tracking and eigensolves, also 3/6. N propagated raw coefficient
  energy and passed 3/6. Its initial harness error before results was fixed.
- O used normalized activation energy. P is the locked new-seed replication.
  See the archived JSON for all arms, including unsuccessful attempts.

## Locked results

O passed all six paired seeds. P passed all six fresh paired seeds. In P,
worst item MSE was below .038 and minimum observed sign accuracy 1.0.
Phase-end active widths were (4,8,12) or (5,9,13), up to 26,744 numeric
bytes vs 132,096 dense. The long strong-noise M control passed 2/6 in O
and 4/6 in P. P update medians below are medians across seeds in microseconds.

| P condition | E03-E | M | O replicated |
|---|---:|---:|---:|
| Long .01 |810.2|29.2|36.9|
| Long .03 |903.7|47.0|56.5|
| Unit .01 |796.2|37.1|38.5|
| Unit .03 |830.0|29.4|37.2|
| Varied .01 |852.8|35.1|45.8|
| Varied .03 |853.5|28.9|37.2|

O costs more than M. These are different architectures with different
predictions. There is no exact E03 equivalence claim.

## Reproduction

From the repository root, audit the archive first. The drivers write to
runs/. For a fresh full summary run e06l, e06m, e06n, e06o and e06p then
supply runs as the argument to summary_e06. Test conditions are defined
in experiments/noisy.py and experiments/long_stream.py.

~~~sh
python -m unittest discover -s tests
python -m experiments.summary_e06
python -m experiments.preflight_e06 67501
python -m experiments.long_stream 67501
python -m experiments.e06p
~~~
