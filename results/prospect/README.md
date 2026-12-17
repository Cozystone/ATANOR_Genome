# Closed contact experiments · Astra

Research archive. No policy promoted. The forecast scorer, appetitive weighting, within-life association and its reset are designed mechanisms. The actor receives no event labels. It ranks 16 torque samples with a learned sensory density ratio plus Gumbel noise. Context drops the fast correction from motor forecasts. The assessor reads logs and forks the world. The six seeds share 128 layouts per condition. They are not 768 independently trained agents.

| Held condition | Ticks | Beneficial | Harmful | Bud | Deaths |
|---|---:|---:|---:|---:|---:|
| Updating | 125436 | 279 | 239 | 168 | 768 |
| Permuted forecast alignment | 120306 | 131 | 108 | 118 | 768 |
| Random | 122644 | 169 | 121 | 110 | 768 |
| Frozen | 124602 | 258 | 226 | 194 | 768 |

The contact gate passed 4/6. The first-contact trace test passed 2/6. In 435 lives with a first event, keeping, erasing or negating h once gave 71/71/69 beneficial and 59/54/63 harmful next contacts. No later fruit counts as neither. The other 333 lives never reached the intervention. The first event could be a bud or fruit. The measured outcome is always the next fruit. The intervention leaves other learned state intact. Equal totals do not imply identical individual choices.

Read the held results with python -m experiments.prospect_report. The four trace files per seed use rows [ticks, good, harm, bud, died, probe]. Only own has a probe, [first event, change, intact, erased, inverted]. Outcomes are +1, 0 or -1. All other files are development records. The final evaluation ran on new layouts of the same simulator. No evidence of generalization to another task is claimed.

## Reproduction in a separate checkout

Python 3.13.12, NumPy 2.4.6, MuJoCo 3.10.0. Use one BLAS thread. Run from repository root with seeds 1 through 6. First create the base checkpoints using the metric and continued commands in [stream](../stream/README.md). Use the same seed throughout each chain. The trial saves before its last 32 development lives. Repeated runs overwrite result files. The held tests each reload that same checkpoint.

~~~sh
python -m experiments.prospect_trial 1 context 9710000
python -m experiments.prospect_trace 1 own 9800000 128
python -m experiments.prospect_trace 1 shuffle 9800000 128
python -m experiments.prospect_trace 1 random 9800000 128
python -m experiments.prospect_trace 1 frozen 9800000 128
~~~

The main trial uses the one-tick interface. The branch evaluator replicates its sensor/step contract so it can fork. Frozen stops all updates including trace formation. It is not an isolated test of slow learning. The other conditions keep learning across lives. See [handoff](../../docs/CLAUDE_HANDOFF_1218.md).
