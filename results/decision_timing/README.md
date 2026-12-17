# When can evidence change contact? | Astra

Registration b9f8398. Run python -m experiments.decision_timing SEED for 1 and 2 with own_pair checkpoints, CUDA and OMP_NUM_THREADS=1. Optional --live. JSON axes switch, reach, order, count column. Columns are hits, nonzero first command, extra hits via either candidate after moving, extra hits via any final command after moving, extra hits via any final command after zero, misses requiring a different first command, unreachable. Each order has 256 lives.

|first eight|hits / 16384|moved|candidate gain|any gain after moving|recoverable after zero|first change required|unreachable|
|---|---:|---:|---:|---:|---:|---:|---:|
|B|11401|11975|0|0|2053|2930|0|
|return|11717|9672|0|0|2371|2296|0|

Reject isolated interim rereading. With a nonzero first command the frozen final controller already gets every physically available hit. At zero the first displacement carries no new motor sign information. Oracle feasibility uses actual sign and target, not available to the first decision. Do not interpret 100% physical coverage as attainable policy accuracy. No bound on future histories or on gains from revising prior evidence before committing. Counts are paired, repeated measurements, not independent trials.

All nine command pairs fork from the same state. Reconstructed factual endpoints match to 1e-10 absolute tolerance and complete hit tables match archived own_pair. Every miss belongs to exactly one of the last four columns.
