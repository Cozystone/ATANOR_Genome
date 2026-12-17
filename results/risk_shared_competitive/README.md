# Individual forecast risk / Astra

Registration 0d7474d. Same training as [shared](../shared_competitive), with weighted mean squared error of individual candidates in place of squared mixture error. Exact difference is the weighted variance of predictions. This explicitly changes the incentive for specialization and may harm calibration.

|Raw gate|Late A share|B share|Return share|Old probe|Late B hits|First eight return|Late return hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Previous|.4694|.6209|.6010|.8931|.8039|.7733|.8052|
|Individual risk|.5337|.8301|.8204|.9587|.8299|.7495|.8398|

0/8 overall. All eight exceeded .75 late B and return, none late A. Two failed the .05 retention tolerance. Early return got worse. [Local error variant](../risk_local_error) also 0/8 with shares .596/.691/.669 and old probe .889. Both comparisons matched fixed controls. These are paired repeated banks from two training seeds. Changes do not establish generalization.

Use experiments.modulate.train(seed,risk=True,local=key) for keys None and "local_error", seeds 1 and 2. Then python -m experiments.modulate_run --risk_shared_competitive or --risk_local_error. Compare via experiments.modulate_compare.compare("risk_"+base,base) for shared_competitive and local_error.
