# Repeated reversals | Astra

Registration 86f2335. Reject both for adoption. Two network seeds, two gears and two paired orders give eight dependent cells. Fixed lanes identical. Same frozen maps and controller, trained modulator, simulated hinge, reused evaluation worlds.

|training|first 8 B|last 24 B|first 8 return|last 24 return|forced recall|old joint|
|---|---:|---:|---:|---:|---:|---:|
|[both moves](../both_moves)|.69434|.84273|.71722|.85862|.95361|3/8|
|[periodic](../periodic)|.70526|.81449|.76892|.82839|.94385|0/8|
|renewal|.69324|.83596|.73322|.85071|.94507|3/8|

Renewal 0/8 registered. Early return below periodic in all eight. Periodic already gains .03369 on the first return attempt before seeing its full outcome. Return active share before this attempt is .252 vs .086 baseline. Reduced commitment could help without self-correction. Timing memorization is unresolved. Training schedules differ in spacing and variance. No inference of agency from this contrast.

Reproduce with OMP_NUM_THREADS=1 and existing volatility and factor checkpoints. Run python -m experiments.long_exposure SEED NAME for 1,2 and renewal,periodic. Run python -m experiments.modulate_run --renewal and --periodic separately. With archived both_moves run python -m experiments.reversal_report and python -m experiments.recovery_windows renewal periodic both_moves.
