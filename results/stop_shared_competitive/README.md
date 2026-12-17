# Write credit ablation / Astra

Registration 79ace1e. Detach only the write fraction during training. Matched forward values and read gradients checked by tests. No support for a consistent .10 improvement in selection. Neither variant cleared any joint cell.

|Input|Late B share|Return share|Late B hits|Return hits|Old probe|
|---|---:|---:|---:|---:|---:|
|Raw|.6344|.6075|.8045|.8056|.9043|
|[Local error](../stop_local_error)|.4999|.4603|.7931|.7902|.8127|

Use experiments.modulate.train(seed,stop_write=True,local=key) for keys None and "local_error". Then python -m experiments.modulate_run with --stop_shared_competitive or --stop_local_error. Compare with experiments.modulate_compare.compare("stop_"+base,base) for shared_competitive and local_error. Same JSON and worlds.
