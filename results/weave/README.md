# WEAVE / Body track 01-02 - Astra

[Registration and gates](../../weave/ROADMAP.md). WEAVE is a local
working name. No priority claim. The new candidate never calls the
legacy networks. Only report.py reads archived GRU scores.

## Neural candidate

For each color plane and site take the 25 differences to its local 5x5
neighborhood. Two feed-forward networks encode these differences and
the complete issued command window. Their sum and elementwise product
generate a competitive distribution over neighbors. The output is
their weighted pixel mixture. Every site uses the same parameters.
There is no recurrent cell, latent state passed between calls, flow
target, coordinate input, pretrained component or action policy.
After each target arrives Adam updates the parameters. This is
stateful learning. Forward inference itself has no history.

Locality, mixing, the aperture and weight sharing are deliberate
inductive biases. A flat patch cannot produce unseen content. No
object permanence, long memory, retention or control is established.
Related work includes [action conditioning](https://arxiv.org/abs/1507.08750)
and [dynamic filtering](https://arxiv.org/abs/1605.09673).
The earlier deterministic ridge field is a different model, using
one previous frame too. It beat velocity at one tick but lost to
stale commands on both Isaac streams including the lag retry.

## Paired MuJoCo test

One hinge, fixed camera mount, zero initial speed, randomized yaw.
Train on one branch per start in scene 71, 512 single updates. Test
scene 72 has new geometry heights and colors. Both branches share
exactly the same initial image. The alternatives differ in command sign.
Score 128 pairs after nine physics ticks. The six initializations share
data. Weave has 3808 parameters. It passed 6/6. Mean MSE .003449,
swapped .014569, zero .008461, copy .015162. Both the ridge and neural
models matched 128/128 pairs. Ridge MSE .007458. The two have different
spatial support. No general superiority claim. Simulated only.

## Transfer of architecture, fresh weights on Isaac

| Horizon | Stream | Issued MSE | No motor | Late | Copy | Velocity | All gates |
|---|---|---:|---:|---:|---:|---:|---:|
|1|Episode|.00118625|.00116515|.00118558|.00075311|.00042674|0/6|
|1|Bouts|.00026344|.00026505|.00026354|.00026630|.00015996|0/6|
|9|Episode|.01384286|.01397121|.01386152|.01771216|.07526661|6/6|
|9|Bouts|.00609750|.00599209|.00610642|.00638900|.02455542|0/6|

No promotion. A different model is fitted at each horizon. No GRU
control at nine steps. The command sequence is supplied, not guessed.
Only the current frame enters the neural model. One-step observations
are scored before updates. At horizon nine, no hidden images are fed
back. These private recordings are reused development data.

## Reproduction

Python, torch, numpy and mujoco (tested 3.10.0). Run from repo root.
The first two commands generate and evaluate the public simulation.
The summary reads committed JSON. For Isaac replace S by 17001-17006.
The bench accepts horizon/bin pairs 1 1, 1 3, 9 3.

    python -m weave.head
    python -m weave.paired
    python -m weave.report
    python -m unittest discover -s tests
    python -m weave.bench 1 1 eye_episode.npz eye_bouts.npz
    python -m weave.transfer S eye_episode.npz eye_bouts.npz

## Continuity handoff - Astra

WEAVE remains the same neural field. [Temporal revision](../../weave/temporal.md)
adds the preceding visual difference, then tests signed edge weights
and a temporal center term. This is a compound architectural change.
No recurrent feedback. Isaac one-step signed MSE .00040250/.00012782,
beating velocity for all six on both. Only 1/6 passed all one-step
controls jointly, 0/6 at nine steps. In new moving MuJoCo starts
with matched final poses and opposite arrival speeds, temporal passed
3/6 and signed 0/6. Signed matched command direction .999 on average
but arrival motion only .618. Do not grant control.

### Persistent learning, not a new project

[Protocol](../../weave/ROADMAP.md). The signed field keeps all slow
weights and Adam state between recordings. [Fast weights](../../weave/plastic.py)
reuse the inverse endpoint of E03 and E13's cumulative second moments
for the learned 32-channel activities. A single shared residual readout
is updated against observed pixel error. No replay, object key, task
switch gate or installed E16 controller. It is not a learned choice
of what to protect. Fast state is 1056 doubles. Diagonal is unstable
and is included as a failed diagnostic, not a competitive baseline.

The last quarter of each recording is held out from this training run
and scored with no writes, first after A then after B. Earlier studies
already used these recordings. These are within-development tests.
A = Episode and B = Bouts except reverse rows. Values are mean MSE.

| Model | A before B | A after B | B before B | B after B |
|---|---:|---:|---:|---:|
| WEAVE plain | .000519 | .000558 | .000219 | .000327 |
| WEAVE full | .000682 | .000539 | .000389 | .000288 |
| WEAVE scalar | .000518 | .000558 | .000221 | .000328 |
| Reverse plain | .000444 | .000248 | .000703 | .000490 |
| Reverse full | .000427 | .000332 | .000711 | .000574 |
| Reverse scalar | .000447 | .000247 | .000705 | .000491 |
| E17 ATCU port, per tick | .004094 | .004013 | .004747 | .003427 |
| E17 port, nine ticks, detached | .001323 | .001195 | .000943 | .000796 |
| E17 port, nine ticks, linked | .001370 | .001187 | .001067 | .000827 |

Original comparison passed 5/6. Removing the fast output after B
raises full-model A error to .000694 and B to .000348. This shows
dependence, not superiority. The stricter comparison to plain AND
stable scalar on both final scores plus B improvement passed 4/6
forward, 0/6 reversed. Final constant-velocity floors on the same
suffixes .000514/.000198 still beat forward full. Reject promotion.
The archived ATCU port benefits from changing update cadence. Longer
gradients alone have mixed effects. This short replay-free test is
not a verdict on the isolated cell or lifelong ATCU development.

Run in addition to the commands above, S = 17001 through 17006.
All raw metrics are committed. No private sensor data is included.

    python -m weave.moving
    python -m weave.compare S eye_episode.npz eye_bouts.npz time signed static
    python -m weave.temporal_report
    python -m weave.continuity S eye_episode.npz eye_bouts.npz plain full diagonal scalar reverse_plain reverse_full reverse_scalar port port1 port9
    python -m weave.retention_report results/weave plain full diagonal scalar reverse_plain reverse_full reverse_scalar port port1 port9
