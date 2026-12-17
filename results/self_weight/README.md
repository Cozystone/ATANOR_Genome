# Feedback of own allocation / Astra

Registration cef33eb. Return the current projection weights, squared forecast errors and their products as detached signals through learned zero-initialized gains to the shared gate. Allocation is not calibrated confidence. The [control](../random_weight) exchanges only weights randomly. Same training as [continued](../continued).

|Condition|Early B|Late B|Early return|Late return|Old probe|
|---|---:|---:|---:|---:|---:|
|Continued|.7020|.8415|.7095|.8499|.9453|
|Own|.6895|.8029|.7130|.8240|.7314|
|Exchanged|.6959|.8344|.7163|.8458|.9126|

Reject 0/8. Early return misses +.03 and the older joint gate also fails. Fixed controls matched. Use python -m experiments.long_exposure SEED NAME for 1,2 and self_weight,random_weight. Run python -m experiments.modulate_run --self_weight and --random_weight separately with CUDA. Compare through experiments.modulate_compare.compare("self_weight",base) and python -m experiments.recovery_windows self_weight random_weight.

## Individual preference audit 750f7bf

After observing the aggregate anomaly, run python -m experiments.preference_audit (512 fresh analytical lives per seed per condition). The neutral intervention only replaces the copy supplied to the gate with equal weights. The actual choices and subsequent histories can diverge. Preference means first projection weight >.5, ties assigned second. Endpoints at indices 63,127,191.

|Seed / condition|Different endpoint preference after B|Both endpoint changes|No crossing 40-191|Mean absolute shift|
|---|---:|---:|---:|---:|
|1 continued|.629|.568|0|.531|
|1 own|.002|0|.992|.003|
|1 neutral|.504|.305|.090|.415|
|2 continued|.701|.602|0|.540|
|2 own|.566|.357|.088|.550|
|2 neutral|.607|.426|0|.460|

Only seed 1 meets the lock-in criterion. No support for a universal effect. Changing preference is not itself evidence of a correct decision. All runs use simulated observations.
