# Shared allocation / Astra

[Registration 39c12f3](../../docs/SPRING.md). A single learned distribution after movement allocates the update and mixes the next reads. This coupling is imposed. No governing label is provided. The unused second output stays for identical initialization and randomness. The two frozen feature maps are still supplied.

|Input and allocation|Old probe before return|First eight return|Late B|Late return|Joint pass|
|---|---:|---:|---:|---:|---:|
|[Raw separate](../competitive)|.7563|.7659|.7950|.7964|0/8|
|Raw shared|.8931|.7733|.8039|.8052|0/8|
|[Interaction separate](../interaction)|.7195|.7618|.8037|.7998|0/8|
|[Interaction shared](../shared_interaction)|.8665|.7764|.8014|.7999|0/8|

Reject tying alone. The old probe improved in every matched cell for both inputs. This forced read on stable directions does not require autonomous selection. Only seed 1 arm 1 met the five point retention tolerance in both orders. Mean raw active read shares .4694/.6209/.6010 fall short of .75. Late B hits beat equal mixing by only .0067. Analysis uses two seeds and repeated evaluation worlds. Replicating the contrast on a second input uses the same lives.

Call experiments.modulate.train(seed,tied=True,interaction=flag) for seeds 1 and 2 and both flags. Run python -m experiments.modulate_run --shared with --competitive or --interaction. Call experiments.modulate_compare.compare("shared_"+base,base) for competitive and interaction. Fixed controls matched. The runner checks exact per-life allocation alignment. The comparison checks the aggregate including reversed assignments. JSON follows [interaction](../interaction).
