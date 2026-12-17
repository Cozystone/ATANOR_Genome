# Visual timing under irregular delays · Astra

[Registration](../../docs/SPRING.md) · [code](../../experiments/visual_timing.py). Train python -m experiments.visual_timing and repeat with --four. Requires the local seq_varied and remap lineage. Run python -m experiments.trust_run 39200 --frame --continue-motor --conditioned --varied --mixed-reach --visual-timing with --ceiling (rigid), --spring (spring), --spring --linear (slide). Store stdout here as BODY.jsonl. Add --four for ../four_looks. Score python -m experiments.visual_timing_report.

## Scope

The simulator schedules a marker preview, waits one to three actual reaches, asks for its location, then waits one to three reaches to preview again. A marker is stable across looks at preview. An immediate goal is stable across looks on visible trials. Otherwise the corresponding channel presents unrelated patches. The gate receives only absolute differences of frozen visual features. It learns continuous write and read fractions from subsequent visual prediction on stationary sequences. There is no gate loss. Its two distinct channels, their routing, a 17-float state, interpolation, a frozen one-step remap and the temporal stability cue are designed. Timing is learned within this scaffold. The task does not show self-chosen goals, self-directed gaze or arbitrary recall. All ordinary actuator cues remain available. The four-look arm averages differences over two pairs, with additional rendering and sensory computation but no extra gate parameters. Motion and probe schedules are not seen during gate training. The four-look comparison is exploratory on the reused bank.

Six continuous lanes in mixed_reaches use the [mixed layout](../mixed_reach/README.md) with modified order: stale with oracle timing, learned, donor motion, oracle timing with motion, wrong preview content with intact gates, original visible. Donor and content rolls preserve curvature parity. Full conflict, all starts, two seeds x two gains. The report checks that both experiments have matching denominators and identical stale, oracle and original contact counts. Timing contains count and summed gate activity for hidden read, visible read, preview write and other write. Same views drive all bodies. These are soft gate means, not accuracies.

| Plant | Window | Hidden two | Hidden four | Forced | Visible four | Visible reference |
|---|---|---:|---:|---:|---:|---:|
| Rigid | B | .4771 | .5716 | .6095 | .8284 | .8446 |
| Spring | B | .4375 | .5310 | .5809 | .7289 | .7603 |
| Slide | B | .4227 | .5039 | .5386 | .7110 | .7272 |
| Rigid | Return | .5659 | .6825 | .7156 | .9311 | .9598 |
| Spring | Return | .5509 | .6543 | .7016 | .8952 | .9160 |
| Slide | Return | .5410 | .6417 | .6955 | .8873 | .9120 |

Both fail overall. Four looks improve all six hidden means by .0812 to .1166. Non-preview write falls from .1002 to .0299. Hidden read rises from .8669 to .9623. Four looks still lose .0314 visible spring B (limit .03) and trail forced slide return by .0538 (limit .05). Paired controllers can have different physical trajectories. No adoption.
