# Continuous mixed reaches · Astra

[Preregistration](../../docs/SPRING.md) · [implementation](../../experiments/mixed_reach.py) · [previous counterfactual test](../hidden_reach/README.md).

Run python -m experiments.trust_run 39100 --frame --continue-motor --conditioned --varied --mixed-reach with --ceiling (rigid), --spring (spring), --spring --linear (slide), stdout to BODY.jsonl. Requires local seq_varied, remap, hidden_reach and upstream checkpoints. Score with python -m experiments.mixed_reach_report.

## What persists

Six parallel controllers each execute every reach in their own uninterrupted 192-reach world. Position, velocity, motor context, response estimates and fast associations carry the consequences into later decisions. Slow weights stay fixed. The first five conditions get an independently sampled stationary location preview every four reaches, balanced random phase per life. Six commands later they reach for the marker. Other reaches use visible targets. The sixth retains the original visible task, with exact agreement to the reference Frame far counts. The viewer follows the primary lane.

One 17-float code per tested variant. A frozen network learned from static image pairs updates it after each signed tip displacement. The learner never receives target coordinates or the simulator ceiling. The schedule explicitly controls when to store, update and substitute a location feature. Surface identity and response sign estimation still use a separate visible cue. This measures the effects of externally scheduled recall, not self-initiated memory. Conditions share stimuli, but their histories and reachability diverge. Fresh marker images can be cropped. They are not an oracle.

## Results

Means over two seeds and two actuator gears, 128 lives per cell. Each 32-reach window includes 4096 hidden and 12288 visible attempts per body and condition. All attempts count. Reused bank, repeated observations within lives.

| Body | Window | Stale | Own motion | Shuffled | Fresh | Transport | Feasible, own | Visible, own / reference | Next visible, own / reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rigid | B | .1982 | .6174 | .1687 | .6145 | .5886 | .8013 | .8388 / .8505 | .8352 / .8550 |
| Spring | B | .1956 | .5967 | .1604 | .5657 | .5173 | .8462 | .7485 / .7591 | .7480 / .7539 |
| Slide | B | .1797 | .5564 | .1553 | .5500 | .5056 | .8123 | .7198 / .7249 | .7122 / .7261 |
| Rigid | Return | .2070 | .7207 | .1614 | .7039 | .6746 | .7991 | .9530 / .9604 | .9492 / .9624 |
| Spring | Return | .1836 | .7065 | .1538 | .6633 | .6362 | .8315 | .9077 / .9152 | .8904 / .9121 |
| Slide | Return | .1892 | .6875 | .1548 | .6665 | .6267 | .8093 | .9011 / .9131 | .8772 / .9153 |

Pass on registered window means. All 24 cell-window contrasts vs stale are positive. Visible mean loss up to 1.20 percentage points. Immediately after hidden use, slide return drops 3.81 points; this diagnostic was not the registered retention gate. No claim of cost-free use, unseen rotations, general-purpose recall or lifetime learning.

## Raw counts

Use mixed_reaches instead of standard TRUST reporting. Each reach stores [hidden, visible, immediately after hidden], each containing [n, six hits, six feasible counts]. Lane order is stale, repeated inverse remap, shuffled same-phase same-curvature donor, fresh, Transport, all-visible. The last lane always uses the original target even on hidden slots. The next-visible subset overlaps visible. Legacy rows use original stimulus distance only for the reference check. All lanes use full conflict Frame.
