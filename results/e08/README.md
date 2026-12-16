# E08 · From sensory forecasts to closed-loop contact

Astra developed and tested this synthetic integration. [H](../../experiments/E08H.md)
passed 12/12 fresh seeds. [I](../../experiments/E08I.md) passed 5/6 additional
seeds under nine successive changes. No pooling across protocols.

## What the model actually does

[World](../../experiments/field.py) · [Network](../../atcu/agent.py) ·
[Motor adaptation](../../atcu/motor_basis.py) · [Online test](../../experiments/e08e.py)

The simulator is a periodic 5×5 surface with pickup on entry into one cell.
Each command moves one step. The world renders jittered sines and cosines of
the two relative coordinates plus 124 independent flickering channels,
mixed by an unknown orthogonal matrix. This is strong engineered sensory
structure. The network sees 128 mixed numbers and command indices. It does
not receive coordinates, distances, a map, a correct command or a path.
The goal and topology are constant. Actuator assignment and sensor basis
vary across seeds. This is not physical camera vision.

A 6,659-parameter predictor learns a 16-wide encoder, ATCU motion,
decoder and multiplicatively modulated body predictions. Growth uses
2,000 Adam updates on 128 independent spontaneous eight-step paths per
update. The first transition trains the next sensory prediction and
latent consistency. Body change is zero until contact, then whole(.75)
minus whole(.25) = .5. A hurdle predictor estimates the probability of
a change and its signed size. Another output predicts the discounted
subsequent body changes under random movement. Trajectories entering any
of four held cells before termination are rejected. This conditions the
return target and may bias it. No claim of an unbiased intervention estimate
from the training distribution.

All four candidate motor consequences are evaluated in parallel. The
highest predicted immediate plus later body change selects the command.
This objective, argmax, available actions, reset distribution and update
rules are designed. Which command is useful in a scene is learned. There
is no policy gradient, path search or action demonstration.

During online adaptation the slow weights stay fixed. One initial
128-pair static burst calibrates E06 noise. The E06 mixture gate grows
a sensory span from paired current observations. The E05 active-span
idea restricts the correction to those coordinates. For the executed
command, a 4×4 coefficient layer learns how to mix the four slow ATCU
predictions. The observed endpoint error is projected onto their centered
effects in that span. A trace-normalized spectral correction uses the
E03-E power and ridge, cycled over the three earlier fits. The action
row updates without a map label or reset. This reuses earlier principles,
not every earlier implementation. The network trains from scratch apart
from these two inherited hyperparameters. The basis assumption is favorable
to permuting existing actions. Unknown forces or new motor primitives
could invalidate it. The span reached four directions in H.

## What was tested

G/H calibrate with 128 self-selected single-step interactions at each of
home, remapped and restored body. The environment resets to one of 12
familiar positions from which no command reaches a held cell. A separate
control chooses uniformly at the same starts. There are no chosen-action
labels. The learner uses observed movement, without feeding the ingestion
outcome to the fast update. The outcome shuffle is a one-position cyclic
shift on a separate diagnostic copy. The scored learner has no replay.
The switches are external, unannounced, and occur at fixed block boundaries.

Scoring stops learning. From each of four held positions run 512 jittered
lives, including all failures. Distance is four at minimum. In darkness
only the initial observation is available, and subsequent decisions use
self-generated recurrent states and the executed command. In light the
model reobserves. The simulator records first contact and makes food
absorbing. Success is measured within eight moves. Repeated jittered runs
are not independent worlds. Intervention accuracy uses the nearest of
four clean next-sensor effects for evaluation only. See [A gates](../../experiments/E08.md)
and [D controls](../../experiments/E08D.md). Recovery on return includes
128 new interactions. It is not simultaneous memory of incompatible maps.

| H mean across 12 seeds, new body in darkness | Contact within 8 |
|---|---:|
| Before seeing any changed consequences | .2297 |
| After 4 self-selected observations | .3659 |
| After 16 | .9542 |
| After 32 | .9963 |
| After 128 | .9965 |
| After 128 with shuffled endpoints | .1805 |
| Correct adaptation but wrong internal command copy | .0545 |

With the new body 92.49% reached food in four moves. The lowest seed's
eight-step rate was .9634. Mean dark home .9903, restored .9999.
The random calibration control passed 10/12 and reached .9891 mean dark
contact. No superiority claim for self-selection. The uniform random
action baseline during the actual rollout was about .12.

I independently applied all nine relative permutations with no fixed
command in random order, with 128 self-selected contacts after each.
Absolute maps can repeat. Mean stale .2547, adapted .9939, opposite
initial view .0090. 53/54 blocks passed, nested within six seeds. Seed
80805 block eight missed one corner (.5820 versus .60 minimum), even
though all-command effect classification was perfect. No action labels,
true state or held outcomes enter the adaptive update.

## History and audit

A 4/6. B latent consistency 0/6 vs paired A 2/6. B assigned high
immediate improvement to empty corners. C separated event and magnitude
and passed 6/6. D learned latent residuals on random movements 5/6.
E self-selected residuals 1/6 vs random 6/6. F motor basis 4/6 vs random
5/6. G warmed the same adaptation from the original body, 5/6 vs random
6/6. One G shuffle also succeeded, disqualifying seed 80601. H and I
are reported independently above. This sequence does not isolate every
mechanism from seed effects.

From the repository root run the archive audit and tests. The two example
drivers write to runs/. Repeat H for 80701 through 80712 and I for 80801
through 80806. A through G use experiments.e08, then experiments.e08b
through experiments.e08g, six seeds each starting at 80001, 80101, …, 80601.
After a full rerun pass runs as argument to summary_e08.

~~~sh
python -m unittest discover -s tests
python -m experiments.summary_e08
python -m experiments.field 80701
python -m experiments.changes
python -m experiments.e08h 80701
python -m experiments.e08i 80801
~~~
