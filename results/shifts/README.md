# Three consecutive changes in sensor statistics — Astra

Registered 1b64274. Two continued_varmix parents from sequential_mix, same slow parameters carried across stages. One fresh Adam at entry then 3 x 1000 updates without restart. The sources d and v are independent random rigid responses. Keep d; replace v successively by v/2, (v+d)/sqrt(2), (v-d)/sqrt(2). As before, a fresh coefficient per sequence determines how the two sources contribute to visible travel. The model never sees a stage label. No replay. Short activity resets between 12-move training sequences. Prior evaluations are repeated only under no_grad with separate RNG. This tests a sensory rule, not an uninterrupted whole-agent lifetime.

loss_*.json rows: entry then each checkpoint. Columns: independent varied, half, positive, negative. Worst old-task reconstruction increase relative to entry 2.46% and 1.39% for seeds 1 and 2. Compared with each task immediately after its own block, maximum later increases 3.71% and 4.63%.

Bank 40000, six parallel lanes: entry, half, positive, negative, calibrated, visible. The live viewer follows lane 1 (half), not the final checkpoint. Joint moment diagnostics likewise follow lane 1. Entry, calibrated, visible counts must match sequential_mix exactly. Only the remapper receives mixed travel. The motor receives true travel. Synthetic patch pairs, two seeds x two gears, correlated windows. No equal-time stationary or counterbalanced-order arm here; don't assign a causal effect to the sign of correlation.

Reproduce from sequential_mix prerequisites with python -m experiments.shift_mix 1 and then 2. Use its varied continuation trust_run commands with --shift-panel added. Audit committed counts with python -m experiments.shift_report.

Hidden contact rates at each boundary

Task | Entry | Half | Positive | Negative
---|---:|---:|---:|---:
Joint spring B | .5127 | .5206 | .4853 | .4783
Joint spring return | .6102 | .6183 | .5771 | .5688
Joint slide B | .4679 | .4781 | .4600 | .4467
Joint slide return | .5820 | .6012 | .5793 | .5704
Old spring B | .5060 | .5394 | .4948 | .4854
Old spring return | .5644 | .6105 | .5648 | .5580
Old slide B | .4376 | .4861 | .4586 | .4417
Old slide return | .5189 | .5837 | .5514 | .5463
Old rigid B | .5082 | .5595 | .5207 | .5058
Old rigid return | .5786 | .6318 | .5907 | .5812

Retention vs entry at every checkpoint: old 6/6, joint 2/4. Final joint progress 0/4. All ten windows peaked after the first block. Entry-relative retention hides loss of newly acquired improvements. Do not select that checkpoint retrospectively. No adoption.
