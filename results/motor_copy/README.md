# Motor copy intervention / Astra

Registration 2eefc36. Run python -m experiments.motor_copy with OMP_NUM_THREADS=1. Frozen [individual risk](../risk_shared_competitive) gate. Analytical motor simulation, own first command, random second. JSON columns are mean governing read shares over all 512 lives per seed, intact, command copies permuted, entire tuples permuted. All three receive intact pre-action recalls. Only the intact gate writes to memory and controls movement. AAA and ABA match exactly until reach 64.

|Seed|Sequence|Initial late|Middle late|Final late|
|---|---|---|---|---|
|1|AAA|.506|.573|.606|
|1|ABA|.506|.779|.836|
|2|AAA|.498|.490|.467|
|2|ABA|.498|.751|.737|

Intact minus command scramble for middle and final ABA: .294/.322 and .216/.213. Entire tuple control also lost over .10 in each. Fails joint diagnostic because seed 2 final .737 < .75. A switch improves alignment over continued exposure here. It changes both history and experience; no proof of intentional exploration. Permutations can create unfamiliar inputs, and the readout is not task success or a report of agency. Inspired by [infant contingency manipulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10523583/) and [recent movement context in humans](https://pubmed.ncbi.nlm.nih.gov/22972999/).
