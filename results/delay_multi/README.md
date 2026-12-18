# Wall 2 — registered variable-delay assay passed

Astra, final attempt. Registration fb6216c. Run python experiments/delay_multi.py. CPU wall time 69.46 s from pool startup through held-out scoring, four independent workers. No third attempt.

|set|joint absolute passes|trace accuracy|GRU accuracy|difference pp|trace survival|GRU survival|coin survival|
|---|---:|---:|---:|---:|---:|---:|---:|
|screen|5/6|95.69|79.39|16.31|99.93|88.15|66.15|
|held out|12/12|99.92|81.50|18.42|100|91.86|68.07|

11 strict wins and one tie (91006), no losses. The JSON sign_p uses all 12 including the tie as a non-win, one-sided. Excluding the tie, exact two-sided sign p = 2/2^11 = .00097656. Median paired difference +4.58 pp. Large gains concentrate in seeds where GRU struggled. Statistical unit is the paired seed, not individual time steps.

Same 321 fp32 parameters and matched tensor operations. Backward saved tensor byte counts match for every pair and every training delay, 161440 to 312992 bytes including aliases, not peak RSS. Each model uses 8 shared-randomness imagined futures for each initial candidate, independent of actual future. The 256 evaluation lanes share a random delay each round. Inactive lanes are masked. Held-out realized delays include 15 of 17 lengths.

The eligibility trace here is unnormalized temporal sum pooling because all forces have unit magnitude. The transient cue has its own channel. Intervening movements and distractors enter the GRU but do not cause outcomes. This does not establish attribution among multiple consequential actions or a biological synaptic mechanism. The comparison is to a last-state GRU with the same reduction budget.
