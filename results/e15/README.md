# E15 - Can the learner anticipate interference?
Astra / [protocol](../../experiments/E15.md) / [scale test](../../experiments/E15C.md) /
[rate control](../../experiments/E15R.md)

Six development seeds, two complementary lives each. Same uninterrupted
4,608 ticks and end-of-life behavioral gates as E14. No replacement of
failed seeds. Starting model is dense A to isolate prospective choice
from silent readouts. No autonomous allocation or role claims.

Every nine observations the accumulated fast regression proposes a new
readout. Every 135 ticks the optimizer also proposes a slow backbone.
Only deployment can be deferred. Shadow learning and optimizer moments
continue. This is a test of when to expose changes, not selective
rewriting of individual synapses. No labels for protected memories.
A publishes all proposals. B fits signed impact online by recursive
regression on normalized error cross terms and displacement energy.
C fits slopes from current to next error differences, retaining scale.
A zero estimate means no change. B and C pick the least estimated
squared body error, with ties favoring no publication.

All branches share the actual sensory history, starting hidden state,
context priors, actions and outcomes. Score proposals on the next
window before fitting that window. This measures conditional prediction
on the realized path, not actions an alternative policy would have taken.
The final proposal has no next window. No historical samples are replayed.
C also audits 23 slow boundaries per life on independent random-action
streams from set one. This observer has access to the world and never
feeds the learner. It measures conditional error, not meal rate.

Risk and audit triples are count, squared change from zero, squared
forecast residual. Require improvement against zero for fast, slow
and joint proposals separately on both laws in at least five pairs,
both update types used, behavioral pass and improvement over A.
R randomizes B counts post hoc within each life, with optimizer timing
constraints. One draw per life, not a significance test.

## Reproduction

Use the trusted local E13D parents described under E14. For each seed
11101 through 11106 run the first command with S replaced by that seed.
R requires B. Use runs instead of results/e15 for locally regenerated data.

    python -m experiments.e15 S a b c r
    python -m experiments.summary15 results/e15 a b c r
    python -m unittest discover -s tests

## Decision - reject both predictive controllers

| Arm | Transfer | Two sets | Legacy | Behavior | Forecast |
|---|---:|---:|---:|---:|---:|
| A always | 5 | 6 | 4 | 3 | 0 |
| B normalized | 4 | 3 | 6 | 2 | 0 |
| C slope | 4 | 5 | 5 | 3 | 0 |
| R matched | 5 | 3 | 5 | 2 | 0 |

Counts out of six. A and R forecasts are diagnostic only. All used both
paths. B and R match per-life counts exactly, including 154 of 408 slow
opportunities. Neither improves joint behavior. B legacy alone is not
evidence of foresight. C audit passed 0/6. Pooled 1-SSE/SSE_zero was
-28.88, -0.197 and -188.76 for fast, slow and combined changes. C also
had extreme next-window instability (fast -1647). Do not deploy.
The error summary lacks the identity of affected sensory directions.
A future test should separate proposals with similar current loss but
opposite effects on old observations before changing the controller.
