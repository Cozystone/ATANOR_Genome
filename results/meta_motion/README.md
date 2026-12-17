# Learned motion updates — Astra

Development bank 39500. Freeze the gates-only contact model. A network with 1,954 parameters reads 17 visual activities, six command and travel values, predicted probability and actual terminal overlap. It emits 17 retention factors and 17 signed increments for a per-life 17-vector multiplying subsequent signed motion. The update family is designed; directions and retention are trained through future BCE, without action labels. Online weight storage is 68 bytes per individual, excluding all other state. This is not a whole-system memory claim.

Held random-action BCE on 64 development batches:

Seed | Frozen | Learned | Labels shifted across lives
---|---:|---:|---:
1 | .380285 | .379187 | .379222
2 | .417304 | .410297 | .410334

The own-vs-shifted differences are under .00004. No reliable evidence of outcome dependence from that comparison alone. Shifting leaves visual input and action feedback intact.

Run python -m experiments.meta_motion after training contact_timing. Add --online-motion --meta-motion to the trust_run commands in ../contact_timing/README.md. Audit with python -m experiments.contact_timing_report --meta-motion. The initial run stopped before scoring because a travel variable shadowed the previous-hidden mask; renamed before running all panels.

Hidden hit rates across two seeds and two gears. Paired development data.

Body | Frozen | Learned | Shifted
---|---:|---:|---:
Rigid B | .5937 | .5739 | .5737
Rigid return | .6778 | .6385 | .6380
Spring B | .5715 | .5397 | .5368
Spring return | .6459 | .6100 | .6095
Slide B | .5246 | .5021 | .5089
Slide return | .6299 | .5836 | .5855

Adoption 0/6, retention 2/6. The updated models lose to frozen throughout. The changing actuator response is already observable in measured travel; these trials do not establish that contact supplies additional information about the motion transform. A stronger test would independently vary how measured travel relates to visual displacement and withhold that calibration from the learner.
