# Two delayed causal actions — Astra, registered assay passed on attempt 1

Registration f00ce71. Run python experiments/delay_pair.py. 65.18 seconds through final scoring with six one-thread CPU workers. The training and held-out seed ranges, episode construction, parameter and resource parity, and pass criteria are in preregister.md. No retuning or second attempt.

|Held out|First intervention %|Second intervention %|Combined %|16-round survival %|
|---|---:|---:|---:|---:|
|Squared accumulated motor trace|100|100|100|100|
|Final-state GRU|49.761|49.999|49.880|67.090|
|Uniform sum|50.002|50|50.001|68.359|
|First-order decay|49.998|50|49.999|66.895|
|Random second action|—|—|—|67.220|

Screen 6/6. Held out 12/12, +50.12 percentage points vs final state, 12 wins. Descriptive paired exact two-sided sign p=2/4096. Each seed counts once. Both polarities represented (4 positive, 8 negative). All arms used a common bank of reductions with one fixed selector, 297 trainable parameters, 323504–626608 autograd saved bytes including aliases, matched pairwise. This controls graph budget and does not compare optimized deployment costs.

Each evaluation panel scores all four interventions with common random numbers and verifies both single-action flips change the sign of the real outcome. The first intervention is retrospective given the later action, not a claim about anticipating an unknown second action. For survival a random first pulse is followed by a selected second pulse before drawing the true future. The ranking panel is separate from the survival denominator.

Limits: the outcome depends on absolute displacement, so a squared trace has a strong matching inductive bias. Pulse magnitude distinguishes the large actions. Reversing their order does not change the outcome. The trace squares a weighted sum, not the sum of squares. A nonlinear readout of a plain sum was not tested. These results establish conditional ranking for this particular delayed interaction, not general causal identification, biological novelty or impossibility for other GRUs.
