# Selected observations during development · Astra

[Registration](../../docs/SPRING.md) · [implementation](../../experiments/omission.py) · [paired predecessor](../sensory_budget/README.md)

Train with python -m experiments.visual_timing --four --budget --selected after building the frozen timing gates and upstream checkpoints. Evaluate using the [sensory budget instructions](../sensory_budget/README.md) with --selected added, saving the three files here. Score python -m experiments.sensory_budget_report --selected. The report matches unaffected control counts and denominators to the prior bank. Same six lanes and record format. Tests compare the backwards calculation with direct recomputation of every omission and inspect channel selection at the renderer boundary.

## What changed

For the new selector alone, draw a channel from its own logits after the two initial looks per channel. Render the extra pair only for that channel. Only the selected output is fitted. The target is the increase in summed future visual MSE when omitting that pair and retaining the original preliminary estimates. Negative values are allowed. The target is derived from prediction errors, without an external reward or a label for the alternative. Both preliminary channels, subsequent visual reveals and previously trained two- and four-look gates are still available. Training is stationary, batched and retrospective over 12 steps. Neither on-device lifetime learning nor voluntary stopping is tested.

With other observations fixed, a state perturbation d changes future squared error by A d² + 2 B d per feature. With read r, write w and prediction minus observation e, update A to r² + (1-w)² A and B to r e + (1-w) B backwards. The immediate read effect is evaluated separately. This avoids rerunning a suffix per omission and is exact only for the affine training recurrence with state-independent later choices. The online motor simulation uses nonlinear remapping. No physical counterfactual supervision.

## Contact

| Body | Hidden random B / return | Hidden selected B / return | Combined selected | Combined paired | Best constant |
|---|---|---|---:|---:|---:|
| Rigid | .5299 / .6075 | .5608 / .6468 | .8035 | .8038 | .7936 |
| Spring | .4958 / .5879 | .5301 / .6368 | .7498 | .7506 | .7430 |
| Slide | .4722 / .5717 | .4947 / .6114 | .7292 | .7275 | .7227 |

Pass selected-only proximity on reused bank 39300 (selected minus paired, in percentage points: −.037, −.082, +.168). This is not a statistical equivalence test. Reject overall. The .01 combined advantage is missed on every body using unrounded values. Visible retention misses .03 in rigid return, spring B and slide B. Slide B hidden gain over random is .0225. The selector directs 29.1% of requests to the prospective channel. Each seed/gear cell across the two scoring windows beats both constant strategies on pooled contact. No claim of independent replication.
