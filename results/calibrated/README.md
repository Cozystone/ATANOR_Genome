# First-command calibration | Astra

Registration d1b981b. Reject (0/8). Two seeds x two gears x paired orders on reused banks. Fixed lanes match exactly.

|arm|B first 8|B last 24|return first 8|return last 24|forced recall|zero first command overall|joint|
|---|---:|---:|---:|---:|---:|---:|---:|
|[own_pair](../own_pair)|.69586|.85447|.71515|.86448|.98560|.38083|8/8|
|[displaced](../displaced)|.70520|.82935|.73657|.84934|.94214|.31147|2/8|
|aligned|.69958|.83173|.74054|.84613|.94580|.31360|2/8|

Early return improved in all eight versus own_pair, only four versus displaced. Most of the mean improvement also occurred with reassigned context. Both arms moved more and lost retention despite identical frozen memory parameters. No evidence for reliable use of individual history. The first head predicted immediate touch only during random initial commands. Later costs to future observations were outside its training target. The displaced arm trains with reassignment but receives intact context at evaluation.

CUDA and OMP_NUM_THREADS=1. With own_pair prerequisites run python -m experiments.calibrate SEED for 1 and 2. Run python -m experiments.modulate_run --calibrated and --displaced separately. Run python -m experiments.calibration_report.
