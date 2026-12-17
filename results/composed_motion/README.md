# Learning motion without losing the old frame — Astra

Registered in 44fb0d7. Development bank 39500 reused, not independent replication. Same two training streams as joint_motion. Add one training loss to contact BCE. Apply the trainable visual remapper three times to each of two sensory strips. Compare with the original frozen network applied once to their summed measured displacement. The reference network costs extra training compute and storage but is absent from the candidate at deployment. This uses scalar additive travel and a learned reference, not ground truth position. It need not extend to rotations about different axes.

Held random actions (396000 + seed, 64 batches). Mean squared difference from frozen single-step reference:

Seed | Original | Contact only joint | Composed | Composed contact BCE
---|---:|---:|---:|---:
1 | .05495 | .55742 | .02020 | .37846
2 | .07588 | .74916 | .04682 | .42056

To reproduce, follow ../contact_timing/README.md with --joint --composed appended to training, check, and trust_run. Compare with --joint --check alone. For the committed data run python -m experiments.contact_timing_report --composed. This also checks unchanged controls against original data. No checkpoint or physical camera data included.

## Decision

Both recovery and adoption missed in all six windows. Hidden rates by body and window, two seeds x two gears averaged:

Body | Joint alone | Composed | Gates only
---|---:|---:|---:
Rigid B | .4560 | .5539 | .5937
Rigid return | .4903 | .6206 | .6778
Spring B | .4140 | .5170 | .5715
Spring return | .4617 | .5993 | .6459
Slide B | .3975 | .4877 | .5246
Slide return | .4494 | .5687 | .6299

Visible retention passed throughout. Despite better three-step consistency than the original, the candidate still loses 3.69 to 6.12 percentage points against gates only. Inspect seed heterogeneity before averaging: on every window both seed 2 gears lost at least five points vs prior, while seed 1 stayed within two. A smaller feature distance on random actions does not guarantee equivalent choices on self-generated sequences. Keep existing motion model.
