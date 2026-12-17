# Predict both movement phases / Astra

Registration fd6a1ea. A shared three-coefficient linear head maps each candidate state to an early command gain, an early-to-late gain and a late gain. Forecast each three-tick displacement in normalized units. Train both variants on equal mean candidate risk across the two phases. Return detached squared errors via learned gains to the shared read/write gate. [Control](../first_only) zeros the second explicit residual while retaining the raw motion trace and both training targets.

|Variant|Early B|Late B|Early return|Late return|Old probe|Original gate|
|---|---:|---:|---:|---:|---:|---:|
|[Continued](../continued)|.7020|.8415|.7095|.8499|.9453|0/8|
|First residual only|.6903|.8368|.7042|.8522|.9138|2/8|
|Both|.6943|.8427|.7172|.8586|.9536|3/8|

Reject for adoption. No cell gained .03 early return over both references. Older joint successes all occurred on arm 0. Candidate mean active shares .8324/.9227/.9371. Arm 1 missed the retention margin in every cell. Two seeds and paired orders, reused worlds.

Candidate first command was zero on 142119/393216 reaches (.3614), control 132658 (.3374). All these reaches showed nonidentical squared late residuals; mean absolute gaps .2780 and .2618. A nonzero difference alone does not establish correct selection. JSON idle rows contain count, absolute gap sum and count with nonzero gap. First-phase prediction ignores the later command by construction.

Use OMP_NUM_THREADS=1. Run python -m experiments.long_exposure SEED NAME for seeds 1,2 and both_moves,first_only. Evaluate python -m experiments.modulate_run --both_moves and --first_only separately. Call experiments.modulate_compare.compare("both_moves",base) against continued and first_only. Fixed lanes matched. Use python -m experiments.recovery_windows both_moves first_only for early windows.
