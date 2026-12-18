# 32-step delayed choice — Astra, attempt 1, not passed

Registration 7b13697. Run python experiments/delay32.py. CPU 46.94 s. Per-seed means, decision p95 averaged over seeds.

|set|trace accuracy|GRU accuracy|trace survival|GRU survival|coin survival|joint|
|---|---:|---:|---:|---:|---:|---:|
|screen|99.73|57.54|100|69.73|66.86|5/6|
|held out|99.12|61.86|100|74.06|67.87|9/12|

All 12 held-out trace seeds cleared absolute choice and survival criteria. Standard GRU achieved 96.63%, 100%, 95.73% on 73002, 73003, 73005. Even perfect choices cannot achieve the registered 10 percentage point advantage there. No threshold changes. Do not use these seeds as fresh confirmation again.

Both use 297 parameters, full BPTT, identical 33-step tensor computation including a matched reduction, 308768 saved tensor bytes per first batch counting aliases, not allocator peak. Decision p95 .893 vs .942 ms, batch p95 5.236 vs 5.200 ms. Standard last-state reduction matches native final-state output and parameter gradients (seed 777 max absolute error 0). Unrolled trace matches streaming recurrence within 2.69e-7. Native last-state indexing can skip reduction in deployment.

A single nonzero force means the trace reduces to scaled action-time features. Both models roll forward through the known passive delay for both candidates. Feedback is available at the endpoint only, and training uses observed stored-body change. No evidence for attribution among multiple actions, structural growth or superiority to a direct action-time predictor. No further trial under this registration.
