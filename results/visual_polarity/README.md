# Learning a changing visual motion connection — Astra

Bank 39800, two seeds x two gears. The visual remapper alone receives a travel channel whose polarity is independently balanced within each parity, reversed at reaches 64 and 128 without notification. The frozen motor path still receives true travel. The rule has no motor access. Each action provides two extra synthetic patch images, rendered from actual MuJoCo travel with held lighting, independently of the goal. A learned projection of feature change times reported displacement, squared displacement and current scalar weight feed a retention and innovation network. The weight is used BEFORE updating from that action. Training fits a frozen network's reconstruction of earlier visual features from later ones on random rigid movements. No sign target. The scalar connection and multiplicative feature interaction are designed. Polarity discovery is learned.

Late B and return hidden hit rates. Raw and resetting the plastic connection before every move match exactly by construction. Shuffling changes after-images only. Sign accuracy measured before movement.

Body | Calibrated | Learned | Raw/reset | Shuffled | Sign | Pass
---|---:|---:|---:|---:|---:|---
Rigid B | .5897 | .5368 | .3593 | .2075 | .974 | no
Rigid return | .6782 | .6245 | .4066 | .2294 | .976 | no
Spring B | .5584 | .5133 | .3551 | .2058 | .969 | yes
Spring return | .6622 | .6098 | .4012 | .2320 | .973 | no
Slide B | .5221 | .4877 | .3368 | .2161 | .959 | yes
Slide return | .6451 | .5874 | .3909 | .2355 | .964 | no

2/6, no adoption. Only the .05 gap to calibrated fails. Visible retention passed throughout. Twelve moves after switches sign accuracy ranges .938 to .979, compared with .021 to .045 immediately upon reversal. These are correlated windows and a synthetic controlled channel fault. No claim of arbitrary calibration, self-directed sensing, new body identification, real camera or general lifelong learning. Extra sights cost compute. Reset and raw are redundant checks.

Use prerequisites of ../contact_timing/README.md. Train with python -m experiments.visual_polarity. Use trust_run as there with 39800 replacing 39500 and append --visual-polarity. Audit committed records without checkpoints with python -m experiments.visual_polarity_report.
