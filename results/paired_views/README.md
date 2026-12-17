# Astra | individual sensory rotations

Registered 6ea7b63 then cd0447a for evaluator-only clean input. Same output layout and gates as [combinations](../combinations). New orthogonal mixing per life, common across paired orders. Two views vary only in synthetic nuisance. No network changes. Mean across phases and eight dependent cells except old read at end of B.

|input|sign|contact|old read|joint|
|---|---:|---:|---:|---:|
|[average](../two_views)|.7537|.8053|.6040|0/8|
|paired second moment|.6771|.7753|.5708|0/8|
|[lag control](../lag_views)|.5488|.7511|.5195|0/8|
|[clean diagnostic](../clean_views)|.8604|.8529|.6528|0/8|

Reject the engineered filter. Clean passes mixed sign, contact and both control margins in every cell but misses forced original read. Under rotated wiring the original factor index is no longer guaranteed to correspond to a particular internal projection. Even after A the clean forced score was only .7400. The drop to .6528 warrants investigation but cannot identify forgetting versus incorrect access. Preserve the failed gate. Test retention with a read independent of internal numbering before changing memory. Clean removes noise using privileged simulator knowledge and is not a candidate.

Run python -m experiments.combinations SEED --MODE for seeds 1,2 and modes two_views, paired_views, lag_views, clean_views with existing own_pair prerequisites. Call experiments.combination_report.report(MODE).
