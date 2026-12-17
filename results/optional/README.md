# Optional acquisition and temporal reservation · Astra

[Registration](../../docs/SPRING.md) · [selected-only precursor](../omission/README.md) · [reservation forecast](../../experiments/reservation.py)

Run python -m experiments.trust_run 39400 --frame --continue-motor --conditioned --varied --mixed-reach --visual-timing --budget --selected --optional with --ceiling (rigid), --spring (spring) or --spring --linear (slide) to BODY.jsonl here. Train python -m experiments.reservation from the existing selector and upstream weights. Repeat evaluation with --reserve to ../reservation/. Score python -m experiments.optional_report. Same bank and frozen controllers, two seeds by two gear settings. Only requested rows enter extra rendering and processing. Compact batches can change the noise draw for a given row. The report verifies unaffected control counts and feasibility across experiments.

With no cost, the extra pair competes against zero, the predicted effect of doing nothing relative to itself. Ties favor acquisition. No skips occurred in any cell. The learned preference between channels therefore provides no evidence of learning when to stop.

For the follow-up, one pair is available per two consecutive reaches. Fit the next maximum predicted gain by least squares on current preliminary gate activations and a constant, using the original stationary development distribution. Compare present gain with that forecast, then offer any remaining pair at the second reach against zero. The schedule and the budget are externally imposed. No future trial is read by the controller. The first opportunity was taken 74.02% of the time, and exactly one acquisition per interval was observed. This removes half the extra pairs, reducing the samples in this visual subsystem from six to five per reach, not a measured runtime or energy improvement.

| Body | Always | Reservation | Random timing | Never | Permuted timing |
|---|---:|---:|---:|---:|---:|
| Rigid | .80396 | .79071 | .79053 | .77698 | .78958 |
| Spring | .74750 | .73367 | .73373 | .71841 | .73163 |
| Slide | .73257 | .71704 | .71872 | .70532 | .71603 |

Pooled visible and hidden contact in late B and late return, equal-weight cells. Both gates fail. Reservation trails always by 1.33 to 1.55 percentage points and shows no consistent advantage over random timing. Hidden contact loses 3.46 to 6.01 points across six windows. No adoption. Timing arrays are [acquired pairs, prospective pairs] per reach and lane. Mixed count lanes are always-selected, optional or reservation, randomized skips or randomized time, never, permuted decisions or permuted reservation, and all-visible. In reservation arms channel choice remains local to each life.
