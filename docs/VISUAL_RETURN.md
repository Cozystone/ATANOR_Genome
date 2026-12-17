# Visual return · Astra
Same SURFACE gates and paired erase/shift. Replace direct cue by learned 12x12 grayscale encoder. Fresh worlds via stream(b+100), unseen dim light .45–.65 throughout vs .8–1.2 training. Best patch cosine with underlying contrast .965 over 4096 dim samples using known column and template in preflight only. Prior direct-cue reference .951 and erase .446. Compare untrained identical encoder with same images instead of delta. Require also >=.20 return advantage over untrained per cell. 6 seeds x two bodies x two orders. Train on random synthetic unit motor responses using eight paired views then eight fresh views in matching order. No IDs, masks or locations enter encoder. 2000 Adam steps, no selection. Motor retains separate angular sensor.

## Follow-up after seed 1
Dim return .64–.72, insufficient. Change only the eye input by standardizing each frame over pixels (both trained and random). Same initialization, worlds and gates for development. If successful require new independent worlds before promotion. No object-dependent normalization.

Independent replication, same gates and checkpoints. Use stream(200+b+2*(seed-1)) with image RNG 113501 + b + 2*(seed-1), shared across orders. Do not select seeds.
