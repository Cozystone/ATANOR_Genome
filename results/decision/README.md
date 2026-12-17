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
