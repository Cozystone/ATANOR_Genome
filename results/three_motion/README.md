# Three-motion reconstruction — Astra

Registration e7f2034. Same two seeds, block reversal, checkpoints at entry, source draws, per-action patch pairs and update count as ../orders. No weight averaging in either evaluated candidate. Each estimate precedes the corresponding sensory pair. Instead of reconstructing each earlier visual feature from its later view, render a training-only view of the first patch after three successive translations and reconstruct the first feature through three frozen reverse remaps, last motion first. Generator isolation and an equality check preserve the starting image. This is retrospective reconstruction with intermediate feedback, not open-loop planning. Four endpoint losses replace twelve individual losses, so horizon, rendering cost and target density all change. No additional inputs at deployment.

Bank 40000. Lanes one forward, one reverse, three forward, three reverse, calibrated, visible. Viewer shows one reverse. Controls checked exactly against committed panels. Only the visual remapper receives mixed travel. Motor retains true travel. Images are synthetic.

Reproduce ../orders with --three additionally passed to shift_mix, trust_run and shift_report. Run python -m experiments.three_motion_audit with local checkpoints for the secondary analysis. Audit committed physical data with python -m experiments.shift_report --order-test --three.

Secondary analysis (not a selection gate): held_*.json contains four rows per model for independent, half, positive and negative distributions. Each row is one-step and three-step feature MSE on matched fresh 32 x 32 sequences with held light and intermediate angles. Three-step MSE averaged across distributions changed .21579 to .21461 and .21857 to .21702 for seed one, .20899 to .20845 and .21280 to .21296 for seed two. One-step MSE rose for all four. No evidence of a substantial longer-range improvement.

Hidden overlap, worse of two training orders

Task | One | Three
---|---:|---:
Joint spring B | .4783 | .4552
Joint spring return | .5688 | .5274
Joint slide B | .4467 | .4366
Joint slide return | .5704 | .5475
Old spring B | .4854 | .4571
Old spring return | .5580 | .5194
Old slide B | .4417 | .4270
Old slide return | .5463 | .5125
Old rigid B | .5058 | .4807
Old rigid return | .5812 | .5480

Joint gain 0/4, old within .03 of one-step 3/6. Order gaps increased in 10/10. Conservation, progress and full gates missed throughout. Do not adopt.
