# Single-command MuJoCo forks ? Astra

[Registration](../../docs/SPRING.md). Frozen seq_varied. Run python -m experiments.trust_run 26000 --frame --continue-motor --conditioned --varied --fork-actions with --ceiling (rigid), --spring (spring), or --spring --linear (slide), saving stdout to BODY.jsonl here. Run python -m experiments.action_forks_report. The original 192-reach count and feasibility series matched for all 12 cells. Replaying the selected candidate reconstructed each audited outcome.

Late B far reaches. Each column changes a single command after the original prefix, with learned continuation. Each cell shows percent of all attempts rescued by hindsight / pair accuracy among mixed candidate sets. Equal means over two seeds and two gears.

| Body | Actual contact | First (9) | Second (9) | Last (3) |
|---|---:|---:|---:|---:|
| Rigid | 78.25 | 16.88 / 85.89 | 11.36 / 86.77 | 5.55 / 93.21 |
| Slide | 65.48 | 27.19 / 81.14 | 17.70 / 88.28 | 8.33 / 81.64 |
| Spring | 69.09 | 25.44 / 83.34 | 17.83 / 88.43 | 10.74 / 82.48 |

No decision meets the joint rank-learning criterion. With the first command varied, every option failed in 7.33% (slide), 5.47% (spring), 4.87% (rigid). With only the last command left, those rates rise to 26.19%, 20.17%, 16.20%. These sets can overlap. Different option counts and control authority preclude attributing differences solely to neural quality. High pair discrimination can coexist with a bad maximum. Hindsight is privileged, and gains cannot be added or treated as deployable performance.

Each forks entry contains three arrays [attempts, chosen hits, any hits, mixed sets, sum of mixed-set pair accuracies]. Within each mixed set compare all successful vs unsuccessful pairs, counting ties as half. Aggregates do not identify which runner-up succeeded. Synthetic single-actuator simulation, reused benchmark.
