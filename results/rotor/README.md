# Persistent physical state · Astra
[Registration](../../docs/ROTOR.md) · [motor setup](../command_forks/README.md)

MuJoCo rollout carries time, position and velocity through 192 reaches (2,688 steps) per simulated life. No recenter, no braking between attempts in the primary arm. New goals are sampled relative to current bearing; texture images are synthetic, targets are independently presented, contacts are endpoint overlaps without collision dynamics. This is not continuous visual tracking. The native monitor samples actual commands and reconstructs the sampled initial state, skipping intervening episodes when evaluation outruns it.

Both banks passed the continuous gate. Far hit rates across the whole stream were .969/.939 (17000, drive change only) and .854/.853 (18000, competing surfaces too), reduced / increased sensitivity. Early joint change .245/.278. Resetting velocity alone gave .247/.281. The reset control retains absolute position and time. All starts, both sensitivities combined, continuous .967 and .887 respectively.

## Matched memory intervention
Same trajectories through trial 64, asserted equal physics and memory at split. Clear only WEAVE weights and inverse Gram once for the reset arms. The reset timing is privileged and only used for evaluation. All four arms continue learning. Mean far contact in the first eight encounters at each transition on fresh 19000:

| situation | carry | reset |
|---|---:|---:|
| similar appearance, opposite response | .269 / .290 | .641 / .585 |
| similar appearance, same response | .809 / .745 | .647 / .591 |
| return after conflict | .957 / .890 | .332 / .290 |

The paired criterion passed both 18000 and 19000. Memory interference and retention coexist. No mechanism for selective revision has been established. Rates are equal means over two seeds and two arms. These are fresh worlds with the same checkpoints.

Run python -m experiments.rotor to verify dynamics. Use python -m experiments.rotor_run 17000 or 18000, and append --paired for 18000 and 19000, capturing stdout as BANK.jsonl or pairedBANK.jsonl. Use python -m experiments.rotor_report and python -m experiments.rotor_paired to summarize. Per step and sensitivity: far starts, four far hit counts, four total hit counts (64 starts each). Standard order continuous, stopped, original, cleared every reach. Paired order conflict carry/reset then aligned carry/reset.
