# Deciding after contradictory evidence

Astra / MuJoCo contact. Each cell below is one training seed and one
block, never an average of different models. Starts 725300, 725400,
725600, 725700. First two are historical. Last two were held back
for covered, then became development data. All 64 starts are saved,
including ineligible ones. See docs/SPRING.md for registration.

- Decision = own false taste, positive forecast, harmful fruit, truthful
  twin makes a correct direct choice. Recheck and correct on at least
  half the eligible histories with three causal margins. A reversal
  changes feedback only. The opposite-law branch tests actual use.
- Omission = the earlier missing-feedback opportunity with release.
- Original = all eight prior free-contact thresholds, 32 lives per regime.
- Geometry = two forks of that same post-harm state, changing only the
  distance and bearing of a possible further observation. Count both
  wrong and right direct choices. Distance is an opportunity proxy.
  It is not proof of metacognition or calibrated uncertainty.
- No action labels. Training uses a vectorized proxy with simulator
  outcomes for candidate motions, tests use MuJoCo. Extra branches
  belong to the evaluator only at test. No claim of learning from a
  single uninterrupted lifetime.

Run from repo root with locally trained checkpoints under runs/.
See results/conflict for ancestors. Train covered or channel with
python -m experiments.persistent_contact 1 channel (repeat seed 2).
Tied, mirror and invariant use clock directly. For each arm run
python -m experiments.decision_cost channel 725300 725400 725600 725700
and python -m experiments.false_retention channel 1 725300 725400 725600 725700
(repeat retention with seed 2). Read saved results without checkpoints
via python -m experiments.decision_report clock covered mirror invariant tied

The geometry gate was already present in clock. Across 475 pairs,
clock checked 468 near and 227 far. Far direct correct/wrong was
138/96. Tied gave 465/471 vs 225/471 and 134/99. Merely passing the
geometry gate does not certify that direct corrections are trustworthy.

The controls separate several failure modes. Covered predicts a
successor for every command but breaks omission repair. Mirror averages
reflected predictions, invariant also averages the trace, tied projects
the linear vision weights once. Channel learns gain on this projection
with a different corruption distribution. Robust takes the minimum of
two predictors. Local only maintains disagreement for one transition.
Neither learns which predictor to trust. Sensory continues tied using
near outcome errors and matching the uncorrupted twin's old state.
The twin is a consistency target, not a source of actions. All use a
pre-existing GRU, motor library, and long-forecast argmax.

Historical budgets differ. Controls with two predictions cost extra.
This is a diagnostic comparison. All blocks below have now been seen.

Cross uses sensory and channel on identical histories. Relative
subtracts each long predictor's own across-command mean before the
lower envelope. This is a fixed general architectural assumption.
The networks learn forecasts, not the aggregation. No rule maps
contradiction, distance, or object type to behavior. Two recurrent
states and two gain networks share the remaining weights. Support
is limited to single-step decisions. The near control and positive
forecast eligibility use the minimum of both near predictions.

Replay the three fatal paths after a successful sample with
python -m experiments.decision_replay sensory 2 725300.
All remain failures. One diagnostic initially mutated its fork
parent and failed on the third case. The saved replay isolates
the parent and asserts exact agreement with recorded outcomes.

Starts 725300 725400

| Model | Conflict | Missing | Original | Geometry | Joint |
|---|---|---|---|---|---|
| clock | 3/4 | 4/4 | 3/4 | 4/4 | 2/4 |
| covered | 4/4 | 0/4 | 3/4 | 4/4 | 0/4 |
| mirror | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| invariant | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| tied | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| channel | 2/4 | 4/4 | 4/4 | 4/4 | 2/4 |
| robust | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |
| local | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| sensory | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| cross | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |
| relative | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

Starts 725600 725700

| Model | Conflict | Missing | Original | Geometry | Joint |
|---|---|---|---|---|---|
| clock | 3/4 | 4/4 | 3/4 | 4/4 | 2/4 |
| covered | 4/4 | 0/4 | 3/4 | 4/4 | 0/4 |
| mirror | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| invariant | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |
| tied | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| channel | 2/4 | 4/4 | 3/4 | 4/4 | 1/4 |
| robust | 4/4 | 4/4 | 1/4 | 4/4 | 1/4 |
| local | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| sensory | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| cross | 4/4 | 4/4 | 2/4 | 4/4 | 2/4 |
| relative | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |

## Frozen reserve 726100 and 726200

| Model | Conflict | Missing | Original | Geometry | Joint |
|---|---|---|---|---|---|
| clock | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |
| relative | 4/4 | 4/4 | 3/4 | 4/4 | 3/4 |

Both had 250 eligible histories out of 256, not necessarily the
same ones. Clock to relative on the unchanged-law conflict branch:
checked good 162 to 172, direct correct 39 to 44, direct harmful
28 to 12. Direct decisions reverse under the unobservable law flip.
Relative checked 178 times after contradiction and 10 after expected
harm. In 241 cost pairs, near vs far checks 237 vs 109. Far direct
88 correct and 37 harmful. No inference of the hidden law before
evidence, optimal stopping, or learned arbitration established.

Seed 1 at 726200 lost original gate 7. Dark successes fell from
331/482 to 284/430 and the near-only control rose from 186/385 to
227/426. Margin 20.36 to 12.76 pp against 15 required. Exposure
counts depend on trajectories. Clock failed 726100 instead.
No promotion. Two trained seeds recur across blocks.
