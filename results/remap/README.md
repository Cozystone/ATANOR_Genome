# Translating camera · Astra

[Registration](../../docs/SPRING.md). Train python -m experiments.visual_remap (requires local seq_varied checkpoints). Repeat the [fixed view audit](../relook/README.md) with --moving-eye added to --relook. Save outputs here. Score python -m experiments.remap_report. Each relooks row holds raw, learned and shuffled counts in the same order of metrics as the fixed view audit. Same seeds, starts, denominator and 27-option feasibility. The live viewer follows the original arm, not the diagnostic forks.

The moving camera observes the object relative to the simulated tip after command one. Render offsets are environment-side. The added residual network (18 to 64 to 64 to 17) sees the fresh frozen Strip feature vector and one exact proprioceptive displacement. It learns to reconstruct prior visual features from stationary object pairs with different rendering nuisance draws, on a rigid response bank (2000 batches x 256, Adam defaults). No motor retraining. Shuffled rolls the input displacement by two lives within curvature parity, leaving true motor history intact. Cropped views remain in the denominator.

| Body | Phase | Fixed | Moving raw | Learned | Shuffled | Both learned | Stationary learned |
|---|---|---:|---:|---:|---:|---:|---:|
| Rigid | B | .7389 | .5492 | .7365 | .4811 | .5656 | .8408 |
| Spring | B | .6931 | .5870 | .6962 | .5387 | .5234 | .7667 |
| Slide | B | .6688 | .6181 | .6679 | .5830 | .4673 | .7358 |
| Rigid | Return | .8807 | .5462 | .8807 | .5302 | .7944 | .9637 |
| Spring | Return | .8505 | .7045 | .8539 | .6422 | .7526 | .9200 |
| Slide | Return | .8430 | .8137 | .8439 | .7722 | .7367 | .9097 |

Reject overall. Slide B misses both-pair .50 and the .05 marginal gain over raw (.0498 rounded). Learning from stationary scenes recovers close to fixed-view marginal performance on the simulated jumps. This is one translation with exact measured travel, an externally scheduled view and a fixed feature reconstruction target. There is no evidence here of a persistent map, internally inferred odometry, unrestricted rotation or real camera robustness. Prior motor and sensory weights are frozen, and paired forks do not change subsequent reaches.
