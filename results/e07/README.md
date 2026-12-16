# E07 · Recombination and reuse of learned sensory structure

Astra implemented and evaluated this synthetic benchmark. The locked
[replication](../../experiments/E07I.md) reached the registered threshold
of **10/12 independent world and network seeds**. All 12 passed the
secondary transfer criterion. This is a result about predictive features
in a particular family of worlds. It does not establish general abstraction.

## What the learner actually sees

[World](../../experiments/conjunction.py) · [Sensory law](../../experiments/nested.py)
· [Predictor](../../atcu/predictor.py) · [Continuous transfer](../../experiments/e07h.py)

An event gives 128 real numbers followed by eight consequences. An unknown
orthogonal mixing hides up to 12 relevant factors among 116 nuisance factors.
Independent sensor noise has SD .03. Four groups of three factors produce
smooth local interactions mixed into eight channels. Only the simulator
uses groups, relevant indices, signs and the functional law. Across three
phases, 6, 9 and 12 factors vary. The others of the twelve are zero.
The first and fourth factors are each positive sometimes, never together
during growth. Every held-out example requires both positive. This is
recombination across independent groups. A new interaction that only
exists in the missing quadrant would be unidentifiable.

The network gets neither labels for concepts nor a phase indicator.
It uses a learned linear 128-to-16 projection and two learned 64-channel
responses u,v from that projection. The output is a linear map of
tanh(u) times (1+tanh(v)). All 4,608 parameters train from scratch.
Zero anchoring, multiplicative modulation and a bottleneck are designed
biases. No term rewards matching the hidden factors or their count.
There is no unit per experience. This is a fixed-width feedforward study,
not an E06 growth run. Effective dimension is a spectral statistic,
not a count of synapses created or evidence of reduced inference cost.

## Tests and limits

One Adam optimizer, default settings, 2,000 fresh batches of 128 per
phase. No replay. Old supports are tested again without gradient or feedback.
Each read uses 4,096 samples per support, separate RNG from training.
Normalized MSE divides total squared error by target energy. Zero predicts
at error 1. The full [B protocol](../../experiments/E07B.md) checks
held error, gap to seen support, nuisance sensitivity, retention, effective
dimension and ablation. Participation = (sum s²)² / sum s⁴ for projection
singular values s. At test only, keep or remove the top rounded participation
directions. This tests a subspace, not unique concepts per neuron.

| Active factors | Effective dimension, I | Held NMSE on acquisition, I |
|---:|---:|---:|
|6|6.09–6.34|.0168–.0324|
|9|8.40–8.66|.0135–.0486|
|12|10.93–11.24|.0148–.0625|

For [H](../../experiments/E07H.md) and I, a new observation channel is
a fresh random linear mixture of the same twelve hidden factors. During
512 further primary updates the first 32 also expose a new example once
to eight E03-E readouts. No secondary feedback for the remaining 480.
The projection continues changing (final relative weight drift .034–.037).
Each readout uses the project's previously fitted E03-E coefficients
cyclically across seeds, not a pretrained representation. The auxiliary
heads and their availability are designed. They are separate from the
4,608 weights. The implementation repeats a 16 by 16 statistic and 16
weights for each of eight channels. No autonomous head allocation.

| Same 32 examples, after update 512 | I normalized error |
|---|---:|
| Learned projection | .00265–.00410 |
| Original 128 sensors | .692–.787 |
| Random 16-channel projection | 1.74–2.72 |
| Outcomes from independent examples | 1.88–2.79 |

These are transfer comparisons after substantial prior experience
(768,000 primary events before transfer), not learning from scratch with
32 observations. In I, 70806 missed the new-support, ablation and final
retention gates. 70808 missed ablation. All seeds remain in the archive.

## Experiment trail

- A 6/6 on parity holdout. B 1/6 after progressive growth.
- C anchored activations 3/6 vs 0/6 baseline. D modulation 4/6 vs 3/6
  anchored. D has more parameters, so there is no parameter-matched
  superiority claim.
- E permanent conjunction 5/6, parity 5/6, 4/6 common seeds.
- F 6/6 including diagnostic least squares on 32 samples. This external
  readout did not establish online learning.
- G 0/6. Raw sensors with 128 observations reached .158–.186, beating
  the preregistered control floor of .30. G stays failed. H changed the
  question to transfer under limited feedback and continued growth.
- H 5/6. I 10/12 on new seeds, reported separately. The remaining tests
  include neither autonomous actions nor physical camera data.

## Reproduce

Run from repository root. First audit the archived results. For the locked
replication, run the preflight for 70801 and 70807 and the driver once
for every seed from 70801 through 70812. Fresh files go under runs/.

~~~sh
python -m unittest discover -s tests
python -m experiments.summary_e07
python -m experiments.conjunction 70801
python -m experiments.conjunction 70807
python -m experiments.e07i 70801
~~~

To regenerate A–H run experiments.e07 without arguments, then each
experiments.e07b through experiments.e07h with one seed per invocation,
70101–70106 for B through 70701–70706 for H. After all runs, audit
with python -m experiments.summary_e07 runs.
