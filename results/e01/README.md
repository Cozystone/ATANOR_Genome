# E01 · CPU results

[Protocol](../../experiments/E01.md) · [Code at registration](https://github.com/Cozystone/ATANOR_Genome/tree/ea1058a) · [Summary](../../README.md)

Run with Python 3.13.12, PyTorch 2.11.0+cu128 on CPU, one thread per process. Four processes were run independently. Three initialization seeds share the same world and evaluation examples. The unit of replication is a trained model. These samples do not constitute independent replications across environments.

| Report | Seeds passing | Failure that blocks acceptance |
|---|---:|---|
| [Fixed ATCU](fixed.json) | 2/3 | 61101 rotation MSE was about .0515 before phase B and .0234 after, above .02. |
| [Adaptive ATCU](adaptive.json) | 0/3 | Weak rotation extrapolation even before phase B. |
| [Dense matrices](dense.json) | 0/3 | On repeated projection, output direction was often right but magnitude exploded. MSE exceeded one million in each run. |
| [GRU](gru.json) | 0/3 | Poor 40-step extrapolation under this recipe. |

**Decision.** No model qualifies. Keep the fixed form as a reference. Do not infer an advantage for adaptive directions. There is no evidence here that any model solves catastrophic forgetting. Phase B still exercises rotations and adds one new action. This test cannot separate rehearsal through shared dynamics from real protection against interference. The dense baseline illustrates why we retained a magnitude criterion.

Each JSON file contains the four per-seed metrics and the gate result. The suffix 0 denotes after phase A, 1 after phase B. Recompute the table from the root with the command below.

~~~sh
python -m experiments.summary
~~~
