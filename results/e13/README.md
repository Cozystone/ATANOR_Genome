# E13 · New surfaces, old skills

Astra · [Registration](../../experiments/E13.md) · [Fields](../../experiments/field13.py)
· [Online evaluation](../../experiments/e13.py) · [Growth](../../experiments/e13c.py)

## Questions and denominators

The same checkpoint is tested in separate, paired lives. One tests
transfer to never-repeated surfaces. Another learns two successive sets
of four unrelated materials, then tests both in fresh bodies (E12S).
Old controls use the same post-stress parameters, with fresh recurrent
states and no further writes. These are separate tests of a common
learner, not a single life learning all families in succession.

Six seed pairs per series. A pair passes only when both assignments
pass. Need trials are conflicting hints with coupled motion. Count all
such trials, including failure to make contact. Mean rates weight the
two worlds and the six learners equally. Each surface has a random
shared direction with changing sign plus equal-length perpendicular
variation. The direction is independent for each seed; a paired world
has identical appearance with opposite motion. No sign, axis, material
ID, group, change flag or target action enters learning. The world
provides structured sensory channels. The learner receives an inductive
bias from the signed linear plastic readout. This is a test of learning
a relationship inside that class, not general concept invention.

During acquisition all movements are greedy. The transfer test uses
512 more arrivals in a fresh body, all surfaces new, with the original
weights, blank connections or the other world's connections and no
writes. The inference controls receive matching external randomness,
not guaranteed identical trajectories. In the live arm each readout
retains its own backbone and exchanges only plastic state.

## Ablations and adjudication

A uses E12F as trained and reuses its exact E12S archive. B changes
only the deployment update to a normalized delta with no inverse state.
C adds a second meta-learning phase. Within a 96-tick interval, use the
first 48 observations and chosen consequences to fit the connections.
Differentiate the prediction loss on the next 48 through that fit.
D replaces uniform movement in that phase with E10 greedy behavior.
The correction and feedback circuits are used at test. E reweights C
key columns by their learned energy. F replaces eight of D's sixteen
bare streams with new E09 opportunities. No test field is used in
these growth runs. There is no replay list, but the meta-learner does
use temporary batches and differentiable linear algebra.

The transfer and two-set gates are registered [here](../../experiments/E13.md).
For adoption additionally require the original E09 strict checks,
steady need meals >=.85 and pooled switching need meals >=.80 after
both sets. This last check is less comprehensive than E11's full
switching protocol. Development used 11101–6, the original E12S
cohort. Replication uses 11001–6, separate from D development but
already used in earlier studies. Comparisons after D reuse both
cohorts and should be considered exploratory.

## Switching off the statistical table

[Folded](../../atcu/folded.py) G is a change of coordinates. For key K,
inverse precision P and coefficient w, store projections B and v with
BᵀB = KᵀPK and v = Kᵀw. For the current scaled input x:

    a = Bx, b = Bᵀa, r = sqrt(1 + aᵀa)
    v ← v + b (target − xᵀv) / r²
    B ← B − a bᵀ / (r (1+r))

The forward and backward projections implement the old metric. This
is an algebraic factorization, not evidence that the rule emerged.
It removes the explicit covariance table but retains its information.
The private double state grows from 2,176 to 4,624 bytes. G exactly
reproduced all archived D audit metrics on six development seeds.

## Main results

| Arm and cohort | Fresh transfer | Two sets | Old controls | All |
|---|---:|---:|---:|---:|
| A development | 1/6 | 4/6 | — | — |
| B development | 0/6 | 0/6 | — | — |
| C development | 6/6 | 4/6 | — | — |
| D development | 6/6 | 5/6 | 6/6 | 5/6 |
| D reused comparison | 6/6 | 4/6 | 5/6 | 3/6 |
| D direct E10 updates | 6/6 | 5/6 | 2/6 | 2/6 |
| H development | 6/6 | 6/6 | 5/6 | 5/6 |
| H reused comparison | 6/6 | 5/6 | 6/6 | 5/6 |
| H prospective 11201–6 | 6/6 | 5/6 | 5/6 | **4/6** |

[H](../../experiments/joint13.py) backpropagates the composed forecast
loss into E10 using the actual pre-outcome E11 state and plastic weights
as detached inputs. The optimizer works on a fast copy, with a running
average controlling movement. Over the two-set life the slow pathway
updates 22 times while synapses change on all 3,072 ticks. E11 context
parameters and meta-parameters remain fixed. Evaluation branches stop
writing to isolate retention. Folded H also matched full H records
exactly on development seeds. I, ablating contrast scale, passed none.

[Prospective replication](../../experiments/E13J.md) started with six
unused seeds. Need meals .9536 vs blank .5016 and opposite .0350 on
new surfaces. Set one .9774 and set two .9722. The registered all-gates
result missed: 11201 lost E11 switching; 11205 missed set-one whole
(.7867 and .7863 vs .79 required) despite .927 need meals. No seed
excluded. No claim of matching the absolute performance of a longer
or different task.

### Does nearest appearance suffice?

[Crossed](../../experiments/cross13.py) uses a smaller direction shared
across both contexts and larger class-specific distractors. At test,
exchange the distractors. The nearest noiseless support exemplar now
always has the wrong label. Sensor-only calibration produced zero
nearest and perfect supervised linear accuracy. No label entered
the agent. D passed 6/6 on each exploratory cohort. Prospective H
passed 5/6, .9626 need meals vs .5000 blank and .0260 opposite.
This rejects copying the nearest raw example as a sufficient account.
It cannot rule out similarity in a learned space. The task is linearly
separable and does not establish compositional or symbolic reasoning.

### Moving observation

[Moving](../../experiments/deploy13.py) combines synthetic gain changes
(.5 to 1.5) and noise (.01 to .03) without a still interval. H passed
0/6, .7992. Dividing current sensor magnitude out and restoring cumulative
RMS amplitude passed 6/6 on both exploratory cohorts (.9850 and .9736).
This engineered normalization uses two scalar statistics. It may erase
meaningful magnitude. It does not fix E06 calibration or validate
physical hardware, lighting, blur or a camera.

## Uninterrupted learning

[U](../../experiments/continuous13.py) runs the two quartets and then
the changing surface population in one ongoing body (4,608 steps).
No transition resets. Test fresh read-only clones after all three;
preserve the actor and vary only plastic state in the transfer controls.
V adds all symmetric pairwise products of the learned key alongside
the linear part. This changes the kernel from c to c+c² for inner
product c. W retains that expansion but restores E10's original 1,152
ticks per gradient update. This gives 4 slow updates instead of 34.
Z tests normalized homogeneous quadratic features. These expansions
are designed biases and increase private double state from 2,176
bytes to 186,048 bytes for V/W and 188,496 bytes for Z. They do not
demonstrate autonomous growth or pruning.

## Reproduction

Python and PyTorch, CPU. Use a clean checkout. Recompute the prospective
test from random initialization (training several minutes per group).
The runner will not replace existing checkpoints:

    python -m experiments.reproduce13 11201 11202 11203 11204 11205 11206
    python -m experiments.summary_e13 runs h 11201
    python -m experiments.summary_e13 runs cross 11201

Check the archived metrics and run the implementation tests:

    python -m experiments.audit13
    python -m experiments.summary_e13 results/e13 h 11201
    python -m experiments.field13
    python -m experiments.cross13
    python -m unittest discover -s tests

Audit columns are pair passes for transfer, stress and joint (including
old controls if measured), then mean transfer, first and second meal
rates. Transfer-only groups show one count and one mean. JSON items
for Field are inherited random simulator indices, not material labels.
Do not interpret them as categories.

For exploratory reruns first generate local E12F checkpoints per
[E12](../e12). Load only trusted local checkpoints. Use each seed as
the final argument to the corresponding experiment unless noted:

| Tag | Module under experiments, arguments |
|---|---|
| a, b | e13 SEED |
| c, d, f | e13c SEED c (or d, f) |
| e | e13e SEED after c |
| audit, live | live13 SEED audit (or live) after d |
| flive, i | live13f SEED or e13i SEED after f |
| g, h, x | e13g, joint13, e13x respectively after d |
| fold, moving, adapt, cross | deploy13 SEED TAG after d |
| u, v, w, z | continuous13, e13v, e13w, e13z respectively after d |

The historical D replication generated the D checkpoint inside
live13 SEED replicate. A reads the original archived E12S scores.
The F preset was evaluated only on earlier cohorts.

## Additional results and reruns

| Development | Transfer | Two sets | Joint with old controls |
|---|---:|---:|---:|
| U linear, single life | 3/6 | 4/6 | 2/6 |
| V quadratic | 5/6 | 6/6 | 3/6 |
| W quadratic and matched exposure | 5/6 | 5/6 | 4/6 |

These branches are stress tests. No part of the prospectively registered
H decision depends on their results. W kept all six old checks but
11101 and 11103 missed endpoint whole on different tasks. Early-scope
ablations, new protocols and reused seeds must not be pooled as
independent replications.

For per-seed matched pretests run python -m experiments.pre13 SEED
after generating D and E12F. The e11 field bypasses the plastic layer;
before_meta uses E12F before the D meta phase. All are post-hoc
diagnostics using the same test draws. Paper-style comparisons should
not use them as a reason to discard failed replicates.

### Where an older skill was lost

On identical test draws, 11201 scored .867 with E11 alone, .880
after E12F and .547 immediately after D, **before** acquiring the
two E13 sets. After online exposure the two branches scored .653
and .573. The principal regression predates H's online updates.
Pretests do not change the all-gates decision.

A fresh random axis per seed, complementary assignments and crossed
distractors support a limited claim of transferable association. They
do not test an autonomous choice of representation size. None of
these runs implements autonomous expansion and pruning. Folded
synapses are mathematically equivalent to the original update,
and normalization is not learned. All results are synthetic.

Final Z exploratory joint passes were 3/6 (110), 4/6 (111) and 3/6
(112). In the last group Z retained .9714 and .9695 on the earlier
sets, and reached .9366 on new surfaces. Only 4/6 passed transfer and
5/6 passed the two-set gates. No uninterrupted variant met all gates
in five pairs. The larger kernel is not adopted. Arithmetic averages
never override the individual paired criteria.
