# Rechecking in MuJoCo | Astra

[Registration history](../../docs/SPRING.md). The single-omission behavior
passed on four fresh groups. Double-loss completion and full retention
did not. Do not replace the previous baseline.

## Interpretation and controls

At the first live taste the evaluator copies the same body, law, scene
and neural past. A taste can be left out of neural feedback, keeping
actual calories fixed. Each taste makes the same bud available again
at the next command boundary. Staying pressed cannot trigger another
taste. The agent has to physically leave and return. In the original
unmodified world the bud disappears and cannot be checked twice.
Time intervention changes only scene age. It cannot change the first
choice and does not refill energy. New-site control places a bud elsewhere.
All numbers below use the original site unless explicitly noted.

The old model lost the opportunity to act. With a missing first taste,
changing only time increased retries 8 to 32 of 60 and 6 to 47 of 64.
Moving the bud alone gave 35 and 52. Motor transfer compiled the existing
33 endpoints from MuJoCo impulse responses by bounded linear programming
to rest with two dwell ticks. No action ranking uses a solver. This is
an engineered actuator interface. It knows nothing about the current
scene. On starts 723700 and 723800 exact repair then good increased
from zero to 132 of 247 eligible starts; seed 1 failed one group.

We continued each history2 agent on persistent synthetic layouts and
actual sampled next-view bootstrap, with sensory dropouts. The two fits
differ only in temporal correlation of training sensor loss. Fixed
uniform reliability per life vs independent 50% delivery both average
50%. Given a miss the former prior predicts delivery probability 1/3
before other evidence, the latter 1/2. On development 723900 and 724000
exact single repair then good was 30/233 vs 176/246. The histories
diverge; these are not identical eligible populations. No flag about
omission or count, action label or confirmation bonus enters the model.
The proxy omits the real countdown, clipping and gap timing. These
results are about learned response to missing evidence, not proof of
explicit metacognition. Missing means ordinary drain, not contradictory
or misleading evidence. The behavior may exploit this specific cue.

## Frozen confirmation (724100 and 724200, 64 starts each per seed)

All rows require exactly the necessary additional touches and a positive
fruit in the same scene for completion. Intact means zero extra touches.
The two seeds use the same starts. Reported sums are agent-start pairs.

Seed | Start | Eligible | Intact good | One lost, retried | One lost, complete | Two lost, complete
---|---|---|---|---|---|---
1 | 724100 | 62 | 59 | 58 | 53 | 9
1 | 724200 | 63 | 60 | 57 | 57 | 14
2 | 724100 | 62 | 62 | 41 | 39 | 5
2 | 724200 | 63 | 63 | 35 | 34 | 6

All 256 starts: 244 intact direct good, 183 single-loss complete,
34 double-loss complete. Six lacked an eligible live fork. Three
unnecessary retries after intact feedback. Among 191 first retries,
delivering the new evidence led to one further retry, withholding it
led to 166. With three losses there were 52 third retries vs one if
the second retry delivered. Exact double-loss completion rises to
175/250 with extra time (113 and 62). Triple completion 0 on time
vs 164 with extension. Never count extension as original success.
Original disappearing-bud regression (first 32 starts per group)
passed 3/4 groups; seed 2 at 724100 got 66.3% direct light vs 70%.
No pooled override.

## Reproduction

Use [the previous instructions](../free_contact/README.md) to generate
history2 for both seeds. From root run the commands below, substituting
1 and 2 for S. CUDA for training, CPU for evaluation. SciPy for motor
compilation. Checkpoints stay local.

    python -m experiments.recheck diagnostic
    python -m experiments.recheck original
    python -m experiments.recheck rest
    python -m experiments.recheck frozen
    python -m experiments.persistent_contact S
    python -m experiments.persistent_contact S independent
    python -m experiments.recheck persistent
    python -m experiments.recheck independent
    python -m experiments.recheck_confirm S
    python -m experiments.recheck_report
    python -m unittest discover -s tests -p test_recheck.py

Optional native original-world view: python -m experiments.recheck_confirm 1 view
JSON keys denote position change (0/1), extra ticks (0/120), number
of omitted tastes. Values are additional touches, termination, elapsed
ticks. Null is an ineligible start. Baseline files use the earlier
free_contact schema. Report tuples are any repeat, exact then good,
excess repeats; boolean is the registered single-omission decision.
