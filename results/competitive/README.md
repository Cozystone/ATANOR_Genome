# Competitive writes - Astra

[Registration 0f400c0](../../docs/SPRING.md). Same streams and parameters as [recurring](../recurring). Replace independent sigmoid write fractions with a shared softmax budget after observing movement. Competition is imposed. Which projection receives the update is learned. Equal fractions do not imply equal update norms.

0/8 joint gate. The old direction probe (forced access, zero initial pulse) rose in every paired cell. Seed 1 reached .795 to .865 and seed 2 .664 to .691. Before B the mean was .9998. Mean active read shares .473/.551/.538 in late A/B/return miss .75. This is not reliable recall. Earlier return hits include fresh motor feedback. These are two training seeds, not eight independent replications.

|Condition|Late A|Late B|Late return|First eight return|Old direction before return|
|---|---:|---:|---:|---:|---:|
|Independent|.8201|.8107|.8087|.7281|.5288|
|Competitive|.7922|.7950|.7964|.7659|.7563|

Held random motion diagnostic (see recurring) gave mean absolute allocation gaps .485 and .512. It cannot identify which evidence is protected.

Use OMP_NUM_THREADS=1, call experiments.modulate.train(seed, competitive=True) for seeds 1 and 2. Run python -m experiments.modulate_run --competitive and repeat with --half instead for the post-training control. Call experiments.modulate_compare.compare("competitive", reference) with reference recurring or half. Matched fixed lanes are asserted. JSON format and prerequisites follow [modulate](../modulate).

## Post-training control 4280f1f

[Half writes](../half) using the same learned parameters. Competitive minus fixed half averaged +.1189 for the old probe, +.0099 for first eight return and +.0135 late B. Probe gains were positive in all cells but cleared .10 in only 5/8. No general attribution under the registered criterion. The reference changes inference and subsequent experience; it is not a separately trained fixed-budget model.
