# Separating two mixed travel channels — Astra

Registered 8e4d000. Bank 40000, two seeds x two gear settings. Actual one-axis displacement and an independent random rigid-family displacement are rotated into two sensor channels. Train at multiples of 45 degrees, test at the eight midpoints with unannounced 90 degree changes at reaches 64 and 128. Only the visual remapper receives this fault. The motor still receives true proprioception. Auxiliary patch pairs are synthetic, rendered using actual MuJoCo travel with held lighting. The same architecture as visual_products is retrained with two input and two output channels (656 learned parameters). Each estimate uses prior pairs only. The calibration angle is used to render and audit, never as a target.

Hidden hit rates and mean pre-movement cosine to correct unmixing direction. Single means better of two fixed channels by window. Shuffled breaks after-image correspondence.

Body | Calibrated | Learned | Single | Shuffled | Cosine
---|---:|---:|---:|---:|---:
Rigid B | .5868 | .4769 | .2542 | .1930 | .9303
Rigid return | .6788 | .5431 | .2753 | .2032 | .9264
Spring B | .5697 | .4396 | .2559 | .2108 | .9192
Spring return | .6572 | .5081 | .2638 | .1973 | .9213
Slide B | .5275 | .4241 | .2469 | .1955 | .8947
Slide return | .6386 | .5180 | .2579 | .1988 | .9103

Transfer excluding calibrated gap 5/6; slide B misses .90 cosine. Full acceptance 0/6. Visible retention passed. Shuffled cosine near zero. This does not show two-axis physical navigation, real camera calibration, arbitrary nonlinear mixing or generalization of frozen scalar weights. Both single controls are untrained. Architecture was reused, weights were trained anew. No adoption.

Use the prerequisites of ../contact_timing/README.md. Run python -m experiments.visual_mixture, then trust_run as there replacing bank with 40000 and adding --visual-mixture. Audit committed panels with python -m experiments.visual_mixture_report.
