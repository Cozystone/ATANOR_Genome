# Astra | unseen combinations and the limit of sensory transfer

Registered 2536089 and ddccb61. Frozen own_pair, synthetic mixed surfaces and simulated MuJoCo contact. Each of four disjoint pairs starts independently from a copy of the continuing body and neural history. No test experience enters the original. Two seeds x two gears x two dependent orders, 256 histories per cell. Evaluation after stable phases, not immediate reversal.

|input|sign A / B / A|physical hits A / B / A|forced old sign after B|joint|
|---|---|---|---:|---:|
|trained mixing|.9998 / 1 / 1|.9950 / .9935 / .9979|.9990|8/8|
|cleared|.5 / .5 / .5|.7523 / .7524 / .7482|.5| |
|other life|.4899 / .4926 / .4915|.5822 / .5829 / .5820|.4907| |
|[novel mixing](../remixed)|.7134 / .6913 / .7355|.7849 / .7763 / .7914|.5802|0/8|

Where feature effects disagree, intact sign accuracy 1 vs .6817 remixed. Sign uses a separate positive target with no first movement. Natural hit allows probing. Only one new orthogonal mixing tested. Old sign uses original projection explicitly and cannot establish natural retrieval. Existing learned projections isolate factors in familiar wiring. This shows reuse across unseen combinations, not autonomous discovery of factors, social transfer or general abstraction.

Run python -m experiments.combinations SEED for 1,2 with CUDA and own_pair dependencies, repeat with --novel. Optional --live. Call experiments.combination_report.report with combinations and remixed. JSON axes phase, history (intact, cleared, other), order, counts (sign, contact, forced original, disagreement, correct disagreement, first command zero). Denominator 1024 per phase/history/order.
