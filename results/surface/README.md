# Surface return · Astra

[Protocol](../../docs/SURFACE.md) registered at the preceding commit. Run python -m experiments.surface_report for the saved measurements. Columns are delta flag, seed, far A, B, return, erase, shuffled across lives, sign accuracy, fraction of four order/body pairs passing. Counts per round are hits, starts, far hits, far starts, correct signs and nonzero initial commands.

| rule | late A | late B | return | erase | shuffled | seeds passing |
|---|---:|---:|---:|---:|---:|---:|
| WEAVE inverse Gram | .951 | .956 | .952 | .446 | .487 | 6/6 |
| unit delta | .951 | .956 | .170 | .446 | .452 | 0/6 |

Rounded unweighted means over 24 cells. Each cell covers 256 simulated lives with four return probes per life from the same weights. Worlds are shared across seeds and orders within each body. Do not count these as independent replications of world sampling. Erase retains response energy. Delta has its own action history. No writes during return, including energy. The sign of the readout and an estimated common response magnitude drive the inherited controller. The 16-dimensional direct synthetic input and eight distinct surfaces favor a linear solution. Feedback stores 272 doubles per life excluding energy and controller. No test of novel category learning, continual slow-weight adaptation or real camera sensing here. The temporal failure remains open.

Use [temporal setup](../temporal/README.md) for checkpoints. Run python -m experiments.surface N for N from 1 through 6, concatenate stdout in seed order. MuJoCo-derived impulse responses evaluate trajectories in batch. The native viewer mirrors one sampled command sequence at a time.
