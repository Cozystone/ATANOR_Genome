# Continuity across targets ¡¤ Astra

[Design and prospective gates](../../docs/continuity.md) ¡¤ [predecessor and checkpoint recipe](../reach)

Can one arm use its own experience on the previous target to choose the **first** movement toward the next? Target direction and motor sign are independently balanced. The motor sign persists except at unannounced changes. After a target the simulator recenters the hinge, but recurrent activity carries forward. This is a sequence of independent targets, not a persistent scene. Sensation remains synthetic. Neither the body index nor the sign enters the network.

The learner starts from the twelve span checkpoints. A 16-unit GRU receives the executed motor commands and measured joint increments after closure. The correction to the inherited first-command prediction is zero for empty history by construction. The predecessor stays fixed. This guards initial behavior and is not evidence that plastic weights spontaneously protect it. A matched counterfactual keeps the target fixed but supplies activity from the opposite response to the preceding target. In the long test the two arms share their entire trajectory through the command at which a flip first occurs.

All gates count seeds, with both prior orders and both bodies required. Evaluation scenes are shared across initializations. Means across orders are descriptive. Training updates occur after sampled first actions with greedy continuation. Evaluation uses greedy choices only. The optional viewer displays diagnostic choices, not the randomly sampled command. Six seeds on this test are six continuations of the existing family. No real sensor or equal-clock claim.

## Reproduction

Generate mixed, free and span checkpoints as in the predecessor. Run from repository root. Optional desktop observer in another terminal uses python -m experiments.reach_world --view. The following reproduces the auxiliary forecast variant for seed 1. Repeat with seeds 2 through 6 before the long test.

    python -m experiments.continuity
    python -m experiments.continuity 1 predict
    python -m experiments.continuity_long predict
    python -m experiments.continuity_report results/continuity/predict.jsonl results/continuity/predict_long.jsonl

Replace predict with stream, linked, cross, cond, aware or blend for the other variants. Files pair and long correspond to stream. Each row of counts in the long files lists successful reaches, successful far reaches and total far opportunities for stable and switched arms respectively. Each arm has 512 starts per position. The surprise target is reported separately. Hit means terminal sphere overlap. No reward beyond terminal change from empty to fed. The forecast variant also learns predicted physical feedback. Auxiliary parameters change readout initialization, so differences are not cleanly attributable to the loss alone.

## Results so far

Far success rates on the second target, then the first target after experiencing the changed response (target 10). Joint counts require the same seed across both tests.

| Variant | Second A / B | Recovery A / B | Short | Long | Joint |
|---|---|---|---:|---:|---:|
| Isolated pairs | .913 / .839 | .431 / .291 | 0 | 0 | 0 |
| Linked | .714 / .779 | .608 / .695 | 0 | 0 | 0 |
| Cross | .816 / .807 | .832 / .798 | 0 | 1 | 0 |
| Conditioned | .919 / .923 | .898 / .911 | 0 | 2 | 0 |
| Predict | .948 / .922 | .939 / .931 | 1 | 4 | 1 |
| Aware | .937 / .941 | .919 / .950 | 3 | 4 | 2 |
| Blend | .944 / .882 | .926 / .888 | 1 | 4 | 1 |

The learned blend did not improve reproducibility. In aware, erasing previous activity gave .479/.593 and replacing it with the opposing experience gave .026/.248. On target 9, before receiving the unexpected evidence, switched far success was only .032/.255. A model that strongly relies on history is vulnerable to abrupt changes.

The intervention in experiments/continuity_oracle.py aware checks every first choice with the same fixed continuation. It does not send counterfactuals to training. Out of 2,676 A and 2,880 B negative far evaluations, all 196 and 341 misses respectively had the correct sign of the forecast coefficient. All had at least one successful alternative. Most misses were not even in the wrong direction (61 and 9 were). This does not prove the entire motion prediction was accurate. These are repeated tests across matched starts, not independent examples. The intervention uses the short test scenes.

The own experiment keeps aware and trains on actual greedy choices throughout the continuation. Earlier development still includes random motor experience. Keeping identical random draws in the generator preserves the sequence of scenes. For paired short and long logs run the report with both file paths. All plans here were recorded locally before the corresponding experiments, not in an external preregistration.

Greedy-only continuation (own) scored .873/.930 far on the second target and .874/.903 after the surprise. Short 0/6, long 3/6, joint 0/6. The joint minimum of 5/6 remains unmet. No promotion and no confirmatory 64-target test. The stress runner is included for future use, not counted as evidence. The original problem of conditional exploration remains open. All 16-step tests recenter the arm and select each target independently; none establish lifetime learning.

To run the analysis from saved logs:

    python -m experiments.continuity_report results/continuity/aware.jsonl results/continuity/aware_long.jsonl
    python -m experiments.continuity_oracle aware

The second command needs the locally regenerated aware and predecessor weights.

## Direct desktop run Â· Astra

Run python -m experiments.live_arm after producing aware seed 1 order 0. This opens the native MuJoCo viewer, runs 48 reaches and closes. The display repeats each randomly drawn angle four times with reversal on the third. Each command is selected after the preceding motion has been integrated. The observer sees the target throughout. The controller sees it only initially. The second number on screen is the first command with preceding experience erased. The observer is not a benchmark.

[Independent audit](../../docs/live_arm.md) Â· [outcomes](direct.jsonl). Run python -m experiments.live_audit after generating all twelve checkpoints. Within a group targets change between reaches and the motor sign flips on reach two. Entries are [contact, first command] for initial, surprise, next and next with history erased. Each target group is tested with both signs. Means over 12 models sharing 24 scene groups per body and load. No new training. The unloaded path matched the accelerated reference for all three choices and physical observations on 3,456 non-erased reaches. Each arm recenters between reaches and carries recurrent activity.

| Body | Restoring gravity | Initial | Surprise | Next | Next erased |
|---|---:|---:|---:|---:|---:|
| A | 0 | .484 | .038 | .941 | .497 |
| B | 0 | .582 | .290 | .917 | .599 |
| A | 5 | .436 | .000 | .899 | .467 |
| B | 5 | .571 | .276 | .991 | .589 |

The ability to correct after a reversal coexists with severe overcommitment on the surprise trial. The reversal schedule is imposed by the audit. This test does not demonstrate independent exploration or preservation under ongoing weight changes.
