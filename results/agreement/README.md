# Channel-wise self-comparison / Astra

Registration 0bfd7f8. Compare pre-update recall with full proposed recall via elementwise product and zero-initialized learned gains. Broken control exchanges products between projections with probability one half. Same continuous development and physics as [continued](../continued).

|Variant|First B hit/share|First eight B|First return|First eight return|Late B/return hits|Old probe|
|---|---|---|---|---|---|---|
|Continued|.679/.265|.702/.394|.660/.085|.710/.235|.841/.850|.945|
|Agreement|.671/.248|.699/.371|.663/.082|.709/.214|.840/.848|.927|
|[Exchanged](../crossed)|.678/.294|.704/.429|.662/.092|.712/.238|.842/.850|.934|

Reject. The older 00045c9 gate cleared in 2/8 cells (only seed 2 arm 0, paired orders). Neither met the new early improvement requirement. Average first eight return declined .0009 vs continued and .0034 vs exchanged. Original trajectories already recovered to .800 hits and .668 active share in reaches 9-16 following return. Faster switching is still unresolved.

Run python -m experiments.long_exposure SEED NAME for 1,2 and agreement,crossed, OMP_NUM_THREADS=1. Then python -m experiments.modulate_run --agreement and --crossed separately. Use experiments.modulate_compare.compare("agreement",reference) for continued and crossed. Fixed lanes matched. Run python -m experiments.recovery_windows continued agreement crossed for window start, relative bounds (end excluded), hits and governing share.
