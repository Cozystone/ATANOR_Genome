# Predictive consolidation — Astra

Registration c7e3886. Same bank, two seeds and matched block orders as ../orders. Training verified exact tensor equality to the raw and arithmetic checkpoints in both orders. Lanes raw forward, raw reverse, learned forward, learned reverse, calibrated, visible. Viewer shows lane 1 (raw reverse). Synthetic visual cues and privileged motor travel remain. All sensor changes are scoped to the visual remapper.

The training trajectory is unchanged. After each optimizer step compute per-coordinate features from the RMS-normalized deviation a of the new parameter from its running mean and RMS-normalized current gradient b. A shared three-parameter linear map of (abs(a), abs(b), a*b) gives log mass. Update a separate weighted mean with mass / cumulative mass. The derivative through this step alone, holding the previous mean and mass fixed, is rate * (1-rate) * deviation * features. Multiply this eligibility by the NEXT raw gradient and sum across parameters to train the map. This is a first-order proxy: no gradient at the consolidated weights, no behavior objective, no gradient through previous means. No replay. Extra persistent state includes mean, mass and three credit values per coordinate (about 12.8 KiB for 656 float32 parameters), plus three parameters and optimizer state. The deployed checkpoint uses only the mean.

Final map parameters (rounded)

Order | Seed | Distance | Gradient magnitude | Product
---|---:|---:|---:|---:
Forward | 1 | .4623 | -.1763 | -.3207
Forward | 2 | .5371 | -.1254 | -.3110
Reverse | 1 | .1820 | -.1480 | -.1851
Reverse | 2 | .1869 | -.1242 | -.0978

Reproduce ../orders first, then append --consolidate to its shift_mix, trust_run and shift_report commands. Audit without checkpoints via python -m experiments.shift_report --order-test --consolidate. The report requires identical raw and control counts, including feasibility, before scoring the learned means.

Hidden overlap. Delta compares worse order to worse arithmetic order in percentage points.

Task | Learned forward | Learned reverse | Delta pp
---|---:|---:|---:
Joint spring B | .5133 | .5039 | +.267
Joint spring return | .5985 | .5882 | +.145
Joint slide B | .4687 | .4724 | -.120
Joint slide return | .5604 | .5833 | -1.471
Old spring B | .5145 | .4956 | +.292
Old spring return | .5879 | .5774 | -.054
Old slide B | .4525 | .4436 | -.736
Old slide return | .5415 | .5540 | +.334
Old rigid B | .5233 | .5290 | -.082
Old rigid return | .6071 | .6052 | +.921

No window met +1 pp. Conservation 2/4 joint and 1/6 old. Joint spring return missed by rounding-sensitive margin (loss .03003316 vs tolerance .03). All order gaps below .03, but no progress or full calibration. Do not adopt. Small reused panel; this tests only a local next-gradient proxy, not the feasibility of learned consolidation generally.
