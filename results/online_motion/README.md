# Per-life updates during self-chosen motion — Astra

Registered d50c4dd and 38982c9. Development bank 39500, two seeds and two gears. Each life starts from the contact gates and original visual remapper. Its own 17 x 64 additive output weights start at zero. The frozen terminal motor head predicts overlap for the command actually chosen. After observing that outcome, differentiate BCE through the preceding visual states in blocks of 12 reaches. Adam moments and updates are individual. No gradients through action choice or simulation. No replay across blocks. The last update has no subsequent behavior in this evaluation.

Relative variant only changes the plastic input to feature(state, travel) minus feature(state, zero). This cancels the plastic contribution at rest and requires an additional feature pass. Neither variant learns its update rule. The sensor events, displacement signal and controlled target schedule remain engineered. Contact means geometric overlap.

Hidden rates. Permutation rotates outcome labels by one within the negative control lane. Frozen means the remapper is unchanged; motor adaptation continues.

Body | Frozen | Online | Online permuted | Relative | Relative permuted
---|---:|---:|---:|---:|---:
Rigid B | .5937 | .4916 | .4602 | .5840 | .5520
Rigid return | .6778 | .5164 | .4608 | .6414 | .6016
Spring B | .5715 | .4669 | .4179 | .5561 | .5388
Spring return | .6459 | .4888 | .4423 | .6248 | .5745
Slide B | .5246 | .4358 | .3965 | .5063 | .4987
Slide return | .6299 | .4870 | .4306 | .6030 | .5615

Neither meets adoption criteria (0/6). Relative preserves within .03 in 5/6, missing rigid return. Both lose to frozen everywhere. Beating wrong labels does not establish beneficial adaptation. Keep frozen. Reused conditions, no independent confirmation.

Use ../contact_timing/README.md trust_run commands with --online-motion, adding --relative-motion for the second panel. Audit committed panels via python -m experiments.contact_timing_report --online-motion with and without --relative-motion. Includes identical pre-update hit and feasibility counts, unchanged control counts, finite update diagnostics and all scheduled reaches.
