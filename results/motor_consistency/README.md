# Motor score consistency — Astra

Registered 4317b93. Matched one-step controls and order reversals from ../orders. Training adds mean KL divergence between softmax distributions over nine first-command scores for the observed initial feature and its reconstruction. Both use the same frozen head from seq_varied, evaluated at both signs of RMS rigid response. The distributions are a training surrogate; the deployed controller selects by argmax and conditions on actual history. No action correctness labels or physics gradients. Synthetic patches, visual-path fault only, motor still has true travel. Lanes raw forward, raw reverse, consistency forward, consistency reverse, calibrated, visible. Viewer follows raw reverse.

held_*.json: [top-choice disagreement, KL] per distribution (independent, half, positive, negative), 32 batches each with fresh seed 407000 + seed, intermediate angles and held lighting. Top-choice disagreement barely changed:

Seed | Order | One step | Added score loss
---|---|---:|---:
1 | Forward | .27405 | .27406
1 | Reverse | .27931 | .27927
2 | Forward | .28790 | .28604
2 | Reverse | .29253 | .29232

Post hoc controls, same held samples. Disagreement was .4089/.4148 using the displaced patch without correction, .1171/.1240 with true travel fed to the frozen remapper, .0957/.1043 with a second randomized view at zero motion and no remap. These comparisons localize a substantial gap to travel estimation on this diagnostic. They are not additive error components, a lower bound, or measured rates of real policy errors.

Follow ../orders with --motor-consistency appended to shift_mix, trust_run and shift_report. Run python -m experiments.three_motion_audit --motor-consistency for held diagnostics. Audit physical data using python -m experiments.shift_report --order-test --motor-consistency.
## MuJoCo decision

Changes in hidden contact rate relative to matched one-step controls, comparing the worse order in each pair.

Body | Joint 96 | Joint 160 | Old 96 | Old 160
---|---:|---:|---:|---:
Spring | +.01046 | +.00093 | +.00153 | -.00248
Slide | +.00326 | +.00125 | +.00822 | +.00046
Rigid | n/a | n/a | +.00197 | +.00245

Reject promotion. Joint improvement of .03 over one-step controls passed 0/4. Old noninferiority versus these controls passed 6/6, but retention against historical peaks including order and visible constraints passed 0/6 old and 2/4 joint. Progress and calibration gates both failed in every cell. Next isolate the information available for travel inference before changing the sensory frontend.
