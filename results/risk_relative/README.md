# Relative reliability / Astra

Registration d32228c. The signed difference in squared forecast errors replaces absolute candidate errors in risk_local_error. The [control](../risk_misassigned) randomly exchanges assignment each step. 0/8. Mean active share .5127/.5312/.5016 with late B/return hits .7853/.7892 and old probe .7993. No credit for reliable selection. Fixed controls matched.

Use experiments.modulate.train(seed,local=name,risk=True) for relative and misassigned. Run python -m experiments.modulate_run --risk_relative and --risk_misassigned. Call experiments.modulate_compare.compare("risk_relative",reference) against risk_misassigned, risk_local_error and risk_shared_competitive.
