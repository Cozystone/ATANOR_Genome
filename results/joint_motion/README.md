# Motion crossover · Astra

Paired development study, bank 39500. Joint learning missed 6/6. Crossover diagnostic met its prediction in 6/6. Two seeds x two gear settings, repeated windows, not six independent replications.

Hidden terminal overlap. G = gates trained alone on contact. J = gates trained jointly. Original motion is the pretrained visual remapper. Joint motion is that same network after training with J.

Body / window | G original | J original | G joint | J joint
---|---:|---:|---:|---:
Rigid B | .5937 | .6042 | .4584 | .4560
Rigid return | .6778 | .6738 | .4947 | .4903
Spring B | .5715 | .5720 | .4142 | .4140
Spring return | .6459 | .6503 | .4624 | .4617
Slide B | .5246 | .5244 | .3905 | .3975
Slide return | .6299 | .6277 | .4562 | .4494

Joint contact BCE improved on random development actions (.3803 to .3642, .4173 to .3979), while visual MSE moved in opposite directions across seeds (.2624 to .6021, .4756 to .4562). The behavioral loss follows the changed motion network under both gate choices. This isolates the component, not the mechanism. Random actions, velocity resets and frozen motor decoding may all matter. Keep original motion for now. No adoption or general transfer claim.

Protocol and inputs follow ../contact_timing/README.md. Add --joint to training, checking and trust_run. For the frozen crossover add --cross-motion to that trust_run as well. Audit both committed panels with python -m experiments.cross_motion_report. Exact checks include joint replication, original controls and denominators. The wrong-content lane is replaced by full joint in the crossover only.
