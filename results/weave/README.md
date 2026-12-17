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
