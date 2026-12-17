# Learning from actual contact ? Astra

[Registration](../../docs/SPRING.md). Run python -m experiments.trust_run 26000 --frame --continue-motor --conditioned --varied --contact-feedback with --ceiling (rigid), --spring (spring), --spring --linear (slide), stdout to BODY.jsonl. Run python -m experiments.contact_feedback_report. Reused evaluation bank. Two seeds, two gears, 128 parallel lives per cell. Full conflict far, equal cell means. Targets are simulated terminal sphere overlap, a new binary sensory channel read after the last command. The model never sees the target coordinate or outcomes of unchosen actions.

The first head uses a per-life logit correction on its 64 penultimate activations x. Starting from identity precision and zero residual weights, update precision by p(1-p)xx?, then add the new inverse precision times x(y-p) to the residual weights. Rank-one inverse update, float64, 33280 bytes per life for persistent extra state. Cost quadratic in width. This tests a fixed online learning rule. The rule itself was not learned. Later heads stay fixed. As before, different first choices change the motion history and subsequent sensory stream.

Calibration rows store count, number of changed choices on the actual history, summed squared probability errors for original and corrected predictions of that same selected action before outcome. These Brier scores do not compare independently executed policies. The contact comparison does use independent closed loops paired on the same world draws. No replay.

| Body | Late B original to online | First command changed | Brier original to online | Return original to online |
|---|---|---:|---|---|
| Rigid | .7825 to .7129 | .1823 | .3498 to .1629 | .9347 to .8516 |
| Spring | .6909 to .5970 | .3072 | .3975 to .1994 | .8761 to .8059 |
| Slide | .6548 to .5580 | .3809 | .4120 to .2003 | .8610 to .7592 |

Reject. The readout changed behavior substantially but hurt every late and return mean. Immediately after reversal even chosen-action Brier worsened on all three. Later, improved probability forecasts on executed actions coexist with lower policy success. The comparison cannot distinguish instant misranking from downstream trajectory effects. No claims about the unexecuted candidates.
