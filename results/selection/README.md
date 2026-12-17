# Same-history projection intervention / Astra

[Registration 832a7b5](../../docs/SPRING.md). Run python -m experiments.selection --live with the [competitive](../competitive) checkpoints. Each reach starts from the natural controller trajectory, including its actual physical state and both existing projections. Force a projection for this reach only. The image, relative goal, movement law and elapsed time are shared. The first command is recomputed and its own motion trace goes to the final head. The masked forks replace the three increments with zeros, leaving the actual movement intact. No fork updates subsequent history.

Files contain 192 reaches by eight counts by two paired orders, each out of 256. Rows within a reach are natural, governing, opposite hits, the same three masked hits, and changed first commands under governing and opposite reads. Natural fork end states must match to absolute tolerance 1e-10 and all archived competitive fields must match exactly. The governing label is evaluator privilege. It cannot repair a corrupt projection. This measures one-reach effects, not the value of collecting better histories. Zeroing sensory increments can create unfamiliar inputs.

|Window|Natural|Governing|Opposite|Masked natural|Masked governing|Masked opposite|First changed governing|
|---|---:|---:|---:|---:|---:|---:|---:|
|Late B|.7950|.8387|.7389|.5864|.6725|.5216|.1980|
|First eight return|.7659|.7810|.6772|.5457|.5589|.5110|.1046|
|Late return|.7964|.8466|.7343|.5954|.6933|.5212|.2205|

All natural checks matched. Seven of eight cells meet both late gains. The first cell gained 183/6144 (.02979) in B, below .03. Do not prioritize selection alone. Choice of stored projection matters late in both phases, yet forcing it at return buys only .0151 on average. Joint preservation and selection remain open. These paired cells reuse two training seeds.
