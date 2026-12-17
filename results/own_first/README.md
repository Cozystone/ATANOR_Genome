# Own first commands / Astra

Registration 942ee19. No adoption (0/8). First commands were nonzero 94.67% and 97.84% of the time. Late B .7952 and return .7974 beat [permuted](../permuted_first) by .0008 and .0016. Old probe .8455 vs .8931 for [random development](../shared_competitive). Conditional choice did little at this command diversity. Second movements remained random. This cannot rule out the utility of self-selected experience in general.

Run python -m experiments.own_first SEED for 1 and 2, then python -m experiments.modulate_run with --own_first and --permuted_first separately. Compare with experiments.modulate_compare.compare("own_first","permuted_first"). CPU OMP_NUM_THREADS=1. Same fixed controls and JSON as shared_competitive. Sequential training mechanics checked against vectorized motion.
