# Astra | contact, revision and survival

**Partial behavioral transfer. Full stage gates failed.** Registered joint read c1d70eb. Original ContactWorld, previously unused starts 720300..363 per model. Same starts across arms and network seeds, not 128 independent worlds. No changes to the world or its thresholds.

|arm and seed|stable alive|volatile alive|volatile eligible lives|repaired at least once|repaired and alive|both fruits good alive|
|---|---:|---:|---:|---:|---:|---:|
|cross 1|61|11|58|45|11|64|
|cross 2|61|7|60|31|7|64|
|interaction muted 1|50|1|53|15|1|64|
|interaction muted 2|61|3|58|11|2|64|
|clear 1|33|0|39|0|0|64|
|clear 2|31|0|35|0|0|64|

Out of 64 starts per row. Eligibility is actual hidden flip then harmful fruit in that round and no second flip immediately after. Repair requires eating the good fruit the very next round. Each life counted once, joint includes survival to 1200. Longer survival gives more opportunities. Only 6 and 4 bud checks total in the two volatile groups. No evidence of selective active checking. Volatile survival far below 90%. Replication tests this arm alone against ablations, not all former hypotheses.

## What is learned

Initialize the old controller's GRU, retrain it, replace its readouts. No prior two-projection modulator, no claim of preserving prior tasks. Each possible torque burst learns a spatial projection shared across both retinal channels. Predict change in whole(store) from that activity, current store and recurrent state. Execute the highest prediction. A learned 8 by 6 matrix combines all products of visual and motor/body/light inputs into the recurrent update. No rule maps harm, darkness or an object type to a choice. Fixed action vocabulary, 32 tick lock, implicit passive phase and minimum brightness over a burst are designed interfaces. Random commands during synthetic learning. Physical trajectories from rest, independently sampled layouts including overlaps, independent starting stores and no premature death in training. Evaluation uses actual continuous MuJoCo state, full gaps, drain and deaths. Model does not get event records.

## Separate causal test

2180e5, [fork data](../contact_forks). First eligible isolated harmful contact without darkness during the burst, while alive. Keep actual world, store, history and all sensory inputs except sign of net change supplied to recurrent update. Positive next meal with factual versus inverted feedback 40 vs 2 of 47 eligible and 35 vs 2 of 44 eligible, each out of 64 starts. Factual branches matched subsequent natural outcome. Inversion can be out of distribution. This establishes sensitivity, not self-awareness.

## Decisions and reproduction

- 92cc5fb and dae1f13. Predicting touch along with whole failed volatile survival. Corrected synthetic brightness alignment. Body-only gave 3 and 1 survivors per 32, vs zero erased.
- fc213a1 and c9da7a7. Neutral and recurrent experience selection failed joint retention or cross-seed criteria. 48cce69 duration change failed. No adoption.
- ba07499. Cross on 720100..163 gave volatile 10 and 7 vs 4 and 2 body-only. Stable 58 and 59 vs 55 and 61, missing the allowed one-life loss for seed 2. Keep as research candidate. Local older interaction checkpoints accidentally overwritten were regenerated and verified against all four archived hit, weight, probe and write arrays. New training names are restricted.
- With own_pair dependencies, CUDA and OMP_NUM_THREADS=1 run python -m experiments.consequence SEED contact_cross then python -m experiments.consequence_eval SEED contact_cross --replica and repeat evaluation with muted_cross. Use seeds 1,2. Optional --live. Use --fresh instead for 720100..163 or neither for 32 development starts. python -m experiments.contact_forks SEED evaluates 720200..263. No weights published.
