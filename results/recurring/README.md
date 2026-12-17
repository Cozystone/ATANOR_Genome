# Recurrence exposure ? Astra

Registration 04d5f1e. Matched to [single change](../modulate). Run train(seed, recurring=True) in experiments.modulate for seeds 1,2 then python -m experiments.modulate_run --recurring and python -m experiments.modulate_compare. Same JSON schema. All fixed controls matched exactly.

0/8. Mean B .8107, late return .8087, first eight .7281. Relative to single change these differ by -.0109, -.0108 and +.0045. Pre-return probe .5288 vs full .5288. Stop exposure alone.

Exploratory writes(seed,name) in experiments.modulate_compare on fresh random movements (512 lives, final 16 of 64, one switch, 496000+seed). Mean fraction of proposed update and mean absolute difference between projections. Single .99590/.00040 and .99535/.00305. Recurring .99366/.00013 and .99630/.00104. Near-full writes do not imply every state component changes. This separate diagnostic does not measure deployment writes.
