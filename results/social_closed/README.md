# Stage 3 | Social observation and self-prediction

Astra. Development result only. [Registration](../../docs/SPRING.md).
32 starts per seed (720000..720031). No held-out lives or promotion.
The original simulator and its scorer were unchanged. Survival is logged
only. The task measures which first meal was taken, including misses.

## Which part is new?

* [E15](../e15) predicted whether to publish a proposed parameter change.
  [E16](../e16) regressed the direction of output changes from internal
  changes under candidate writes. Both concern updates already proposed.
* Here a local predictor b estimates a bodily change for each motor
  command. A recurrent correction r predicts the signed discrepancy
  before action. The executed forecast f = b + r determines movement.
  After the movement the network receives its own f and the innovation
  y - f along with sensory features. This changes future state and choices.
  No command for checking, imitating, avoiding or trusting is provided.
* Critical null: b + r can implement a history-only predictor g by
  learning r = g - b. The pair (f, y - f) is an invertible recoding
  of (f, y). Neither residual subtraction nor recurrent activity proves
  self-monitoring. The direct control uses the same capacity and final
  feedback, but scores r directly. No new family of networks is claimed.

## Biological motivation and limits

[14-month-old imitation](https://pubmed.ncbi.nlm.nih.gov/20427052/)
motivated varying demonstrator reliability. [Observational learning](https://pubmed.ncbi.nlm.nih.gov/20660717/)
motivated separate interventions on the observed choice and outcome.
[Early sensory expectations](https://pubmed.ncbi.nlm.nih.gov/26195772/)
support investigating early prediction. These findings do not establish
an innate trust rule, GRU, or a specific comparator. [Meta-RL](https://arxiv.org/abs/1611.05763)
already demonstrates training across tasks to induce within-life
adaptation. This assay cannot establish consciousness or independent goals.

## Same weights across worlds

| development measure | seed 1 | seed 2 |
|---|---:|---:|
| random demonstrator, good first meal | 620/652 | 576/638 |
| after random demonstrator failure, avoid | 290/309 | 278/299 |
| able demonstrator, good | 636/665 | 538/620 |
| after able failure, avoid | 92/99 | 85/91 |
| other follows independent law, good | 211/359 | 172/306 |
| alone, good | 365/567 | 460/701 |
| no observation in random lives | 137/214 | 109/217 |
| masked answer | 194/339 | 238/396 |
| scrambled answer | 320/447 | 307/451 |
| globally swapped color channels, random | 95.6% | 91.4% |
| direct model, random | 83.3% | 89.8% |

Episodes within lives are correlated. Global channel exchange is a
permutation of familiar inputs, not transfer to arbitrary new senses.
Training included synthetic instances of random, able, independent and
absent partners. Gains on the random partner do not imply learned trust.
Independent (<65% both), able (<90% seed 2) and unshown episodes fail.

## Identical past, intervened future

First eligible gap after tick 300, 32/32 starts each. Branch eligibility
uses world internals only in the scorer. Missing choices never count as
preservation or switching.

| branch | seed 1 | seed 2 |
|---|---:|---:|
| original good |32|28|
| other motion fixed, law flipped, choice changed |32|28|
| both original and flipped good |32|28|
| distant types exchanged, same choice |32|28|
| distant types exchanged plus law flipped, changed |31|28|
| own positions exchanged, same choice |32|28|
| feedback hidden, good |16|15|

Seed 2 misses the own-position gate (28/32 < 90%). These are bundled
sensor interventions: changing the law also changes what will feed the
agent. The response to a demonstrator is supported, broad abstraction
and intergenerational transmission remain untested.

## Falsifying the private loop

A shadow network from the other seed sees the identical sensor and
executed command stream. Replace only the forecast used to compute
the acting network's recurrent feedback. Current actuation stays fixed
at intervention onset. Later actions and therefore histories may diverge.
Per-start differences in good fraction, own minus exchanged, random
partner, 95% paired bootstrap interval across starts (not training seeds):
-1.54 pp [-2.94,-0.32] and +1.28 pp [-1.71,+4.41]. Exchanged minus own
MSE on identical completed movement windows is -0.00453 and +0.00009.
Neither supports a consistent private advantage. Old context hurts, but
also removes recent external observations. No proof of self-reference.
The intervention measures reliance on private predictions; it does not
isolate purely epistemic action or improvement of the optimizer itself.

## Reproduction

From repository root with PyTorch, NumPy, MuJoCo and CUDA for training.
Run both seeds before assessment. Example Python:

    from experiments.social_loop import train
    from experiments.social_assay import run
    for i in (1,2):
        for direct in (False,True):
            train(i,direct,closed=True)
    for i in (1,2):
        for direct in (False,True):
            run(i,direct,closed=True)

    python -m experiments.social_report --closed

Fixed 30-tick motor library, pooled retinal intensity and temporal CNN,
a learned retinal projection for each pulse and GRU state. In simulation
the body signal is integrated after subtracting median drift. Synthetic
training approximates aligned observation windows and unoccluded retinal
mass, uses noisily rendered alternative motor outcomes and full sensory
supervision, and has no free-life learning of the motor library. Evaluation
updates hidden state only. The actor sees no phase, regime or object IDs.
The actor ranks predicted store increments, not a separate reward.
A new experimental agent was trained from scratch. No old skills inherited.

[Initial run](../social_loop) has a short first command. [Clock-corrected
control](../social_corrected) used base feedback and a scouting pass.
The final arm changes both trajectory generation and feedback relative to
that interim control. Only within-arm ablations isolate a single change.
