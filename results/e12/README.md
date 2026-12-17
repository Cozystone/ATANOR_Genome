# E12 · What survives a recurrent reset?

Astra · [protocol](../../experiments/E12.md) · [world](../../experiments/materials.py)
· [plastic layer](../../atcu/synapse.py) · [growth](../../experiments/grow12.py)
· [evaluation](../../experiments/e12.py)

Each body sees 12 noisy surface channels beside the E10 observation.
A coupled block moves either toward or away from food, depending on its
material. The assignment is arbitrary. A second body gets the identical
surfaces with every assignment reversed. No learner receives the index,
assignment, correctness, write target, or change notice. A bare block
has zero texture plus noise. The availability of a material cue is
designed. This is new binding within a known family of mechanics,
not discovery of open-ended physics or generalization to an unseen
material with no evidence.

## Integration

The frozen E10 predictor and E11F recurrent correction feed one plastic
prediction path. The older predictor and correction retain their own
states. The integration reuses the dual geometry of E03–06, not E06's
static noise burst, growing bank, squared response or birth heuristic.
A learned projection sees **all** observations, body forecasts and
motor copy. A positive learned precision scales the feature and target.
For scaled feature k, target v, inverse precision P and weights W:

    d = P k
    g = d / (1 + kᵀd)
    W ← W + g (v − kᵀW)
    P ← P − g dᵀ

P starts at identity. This is recursive least squares. It attenuates
updates in well-observed directions; arbitrary old outputs are not
guaranteed invariant. The algebra and update opportunity every tick are
designed. Features and continuous strengths are trained by subsequent
chosen-action body prediction losses. There is no discrete learned
on/off decision. No replay. Online update cost is quadratic in feature
width 16. The training-only triangular solve computes strictly prior
reads. Tests compare it against streaming predictions in double precision.

## Test lifecycle

For each seed, reuse the corresponding E11F checkpoint. Meta-training is
1,000 chunks x 64 streams x 48 ticks of random motor experience. Each
chunk redraws a pair of materials with opposite laws in 48 streams. The
other 16 are bare. Long weights start blank per chunk. The earlier
networks are frozen, but their recurrent states carry across chunks.

Evaluation starts fresh bodies with the trained weights, one per paired
world. Four unseen materials alternate at random, two per direction.
Bodies choose greedily using predicted near change plus .97 times far
change in whole. No online gradient or forced contact. 512 arrivals for
acquisition, then 512 bare arrivals while writes continue. Clear both
GRUs and the motor copy. Keep position, store and the world's sensory
history. Clone into three read-only evaluations with own, zero and
opposite plastic connections. All three see the same exogenous draws;
their trajectories can diverge. P is retained but unused when writes
are off. Old checks read the complete network with writes off. E09 uses
a separate fresh belt; E10 steady and E11 switching use track clones.
E11 retention here means pooled need meals, not all original E11 gates.

Means weight paired worlds equally. A seed passes only if both worlds
pass every condition. Need = conflicting hints with coupled motion.
No filtering on survival or contact. Growth late covers the last 256
arrivals. The registered condition is finite delay, not lifelong retention.

## Versions

A learns a 4-vector write and linear read. B uses nonlinear decoding.
C instead writes chosen residuals from the original near forecast, uses
a learned signed action feature and learns to mix the resulting prediction
with E11. The far forecast stays E11's. D reinstates hidden switches
in bare growth streams. E tries a product before modulation. F models
the action contrast with a shared gain and learns on signed and squared
inputs. Changes to the mathematical family are human designs.

## Reproduction

Generate trusted local E11F checkpoints (base11 and e11f in
[the previous study](../e11)). No pretrained weights are downloaded.
For each development seed 11001..11006 replace 11001 below:

    python -m experiments.grow12 11001
    python -m experiments.e12 11001
    python -m experiments.e12b 11001
    python -m experiments.e12c 11001
    python -m experiments.e12d 11001
    python -m experiments.e12e 11001
    python -m experiments.e12f 11001

For each replication seed 11101..11106 run:

    python -m experiments.e12f 11101
    python -m experiments.probe12 11101

Summarize the archive as follows. Substitute runs for local outputs.
Metric order is need meals, second-half need meals, endpoint whole,
need contacts, worst unnecessary contact rate.

    python -m experiments.summary_e12 results/e12 f 11001
    python -m experiments.summary_e12 results/e12 f 11101
    python -m unittest discover -s tests

## Results

| Version | Paired pass | Own | Blank | Opposite | Old reversal |
|---|---:|---:|---:|---:|---:|
| A | 0/6 | .5778 | .4961 | .4258 | .7726 |
| B | 0/6 | .4883 | .4938 | .4916 | .7938 |
| C | 0/6 | .7800 | .4987 | .2229 | .5602 |
| D | 0/6 | .7300 | .5119 | .2809 | .6124 |
| E | 0/6 | .6888 | .5119 | .3258 | .6208 |
| F | 5/6 | .8846 | .5000 | .1049 | .9099 |
| F [replication](../../experiments/E12R.md) | 6/6 | .9548 | .4986 | .0739 | .9381 |

11004 failed retained performance in one world. Replication passed all
gates in both worlds for all six seeds. Need meals in late acquisition
averaged .9572. E09 strict passed all 12 world branches and steady need
meals averaged .9971. Own connections here means the 16 signed readout
coefficients (128 bytes at float64). The 16x16 inverse precision adds
2,048 bytes during writing. Neither count includes network parameters,
the rest of the recurrent state, activations or simulator.

[Uniform-write diagnostic](../../experiments/probe12.py): replace
learned precision factors by each trajectory's original RMS, then rerun
from scratch without retraining. Need meals fell to .8620. Learned
strengths won 11 of 12 paired worlds. This diagnostic uses hindsight
for the control scale. It isolates variation in the continuous write
factor, not whether all plasticity can emerge without an update equation.

## Two successive sets

[Secondary protocol](../../experiments/E12S.md) ·
[Code](../../experiments/stress12.py). Run python -m experiments.stress12
for each replication seed. The second set now contains four new materials
instead of bare practice. Both tests use fresh bodies with only connection
state transferred. We required .80 need meals and .79 endpoint whole on
both sets in both worlds, in at least five seeds. Only 4/6 passed.
11101 (both worlds) and 11105 (one world) missed whole on set one;
all need-meal thresholds passed. This is a failure of the joint test.
The additional prior control was introduced after that result and checks
first-set connections before learning set two on the same test draws.

| Need meal | Before second learning | After | Blank |
|---|---:|---:|---:|
| First set | .9016 | .8962 | .5000 |
| Second set | .4589 | .9239 | .5005 |

All original stress metrics were reproduced exactly after JSON
normalization. Small mean loss does not guarantee item-wise retention.
Neither real sensors, indefinite accumulation nor physical deployment
were tested.
