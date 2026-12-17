# Matched block reversal and parameter averaging — Astra

Preregistration 025f18d. Same two starting checkpoints, identical samples in each block. In forward order save the CUDA generator state before each block and verify exact equality of every trained tensor after each block to the prior shifts run. Reverse order restores each block's generator state without restoring any neural or optimizer state. Fresh Adam once per order. No samples retained. The running mean of all 3000 post-step parameter vectors costs one additional 656-float copy during training. It does not affect the training trajectory. This is a designed control, not learned consolidation.

MuJoCo bank 40000, lane order forward raw, reverse raw, forward average, reverse average, calibrated, visible. Live lane 1 is reverse raw. Audit prior forward, calibrated and visible hits and feasibility counts exactly. The same synthetic visual cues and true motor travel as shifts remain. Two seeds, two gears; windows are not independent replications. The order contrast includes the identity of the final block; it cannot isolate recency from other order effects.

Reproduce from ../shifts prerequisites and checkpoints. Add --order-test to its shift_mix and trust_run commands. Audit data with python -m experiments.shift_report --order-test. The prespecified conservation test requires the average pair gap <= .03 and both means within .03 of the best prior boundary mean or better, with visible loss <= .03. Progress uses the worse average against entry +.03; calibration separately requires .90 cosine and within .05 of calibrated for both averages.

Hidden terminal overlap

Task | Forward | Reverse | Forward mean | Reverse mean
---|---:|---:|---:|---:
Joint spring B | .4783 | .5144 | .5141 | .5012
Joint spring return | .5688 | .6063 | .6095 | .5868
Joint slide B | .4467 | .4662 | .4699 | .4704
Joint slide return | .5704 | .6034 | .5751 | .5833
Old spring B | .4854 | .5213 | .5159 | .4927
Old spring return | .5580 | .5993 | .5779 | .5791
Old slide B | .4417 | .4708 | .4563 | .4510
Old slide return | .5463 | .5772 | .5381 | .5559
Old rigid B | .5058 | .5421 | .5303 | .5241
Old rigid return | .5812 | .6230 | .5960 | .6010

Raw order sensitivity >=.03 in 8/10. Averaging reduced the gap in 10/10 but met the combined conservation criterion in only 3/4 joint and 0/6 old windows. Joint progress and calibration both 0/4. No adoption. Unlike shifts, the retention reference includes gains after entry, so the two pass counts cannot be compared directly.
