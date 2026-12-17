# Learned aggregation without a fixed slope estimator — Astra

Preregistered bcb0dd7. Same development bank 39900 and controls as ../visual_evidence. Two trained seeds x two gears; repeated windows are not independent. No extra labels. The candidate does not load the regression checkpoint.

Let q concatenate the visual feature difference and the reported displacement. Update the 16 activities by

    s_next = sigmoid(k) * s + (A q) * (B q)
    next_weight = c · normalize(s_next)

Products are elementwise. A, B, k and c are learned through subsequent visual reconstruction. The weight starts at one. The chosen bilinear form, exponential accumulation, normalization and scalar output are design assumptions. Simultaneous reversal of both differences leaves the update unchanged. This does not establish that the model learned least squares. 608 parameters vs 18 for regression; 16 accumulated floats vs two, excluding the output and shared system.

Hidden contact rates

Body | Calibrated | Scalar training | Regression | Learned products | Shuffled
---|---:|---:|---:|---:|---:
Rigid B | .5864 | .3751 | .4991 | .4997 | .1952
Rigid return | .6743 | .4149 | .5870 | .5939 | .2118
Spring B | .5507 | .3696 | .4616 | .4612 | .2130
Spring return | .6557 | .4053 | .5389 | .5526 | .2055
Slide B | .5276 | .3468 | .4304 | .4418 | .2018
Slide return | .6464 | .3983 | .5319 | .5430 | .2178

All six means met the .03 tolerance vs regression and the previous transfer margins. All 24 paired cells improved over scalar training. Visible retention passed. Full acceptance 0/6: hidden gap to calibrated .0804–.1034 exceeds .05. Effective gain MAE was slightly worse than regression in all six windows. Do not claim superiority or adoption. The motor still has true travel; only one visual input is corrupted, with extra synthetic before/after sights.

Follow ../visual_evidence/README.md with --gain --evidence --products for training, trust_run and reporting. The --evidence flag selects the multichannel path; --products replaces its estimator. Audit without checkpoints:

    python -m experiments.visual_polarity_report --gain --evidence --products
