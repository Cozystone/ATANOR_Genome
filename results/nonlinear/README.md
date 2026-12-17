# Nonlinear actuator transfer · Astra

[Protocol](../../docs/NONLINEAR.md). Original motor, GRU, GRU with nonlinear event encoder, exact mapping reference. Late B far hit rates averaged across two seeds and two arms. Each pair is reduced sensitivity / increased sensitivity.

| bank | original | GRU | encoded | exact |
|---|---|---|---|---|
| 11000 | .807 / .753 | .799 / .759 | .813 / .768 | .878 / .793 |
| 12000 | .790 / .739 | .788 / .744 | .806 / .757 | .873 / .775 |
| 13000, actuator only | .953 / .826 | .942 / .837 | .956 / .854 | .990 / .917 |

Both variants miss the five-point criterion. Even exact mapping fell short of that margin on increased sensitivity in both joint switches. The exact mapping is a reference under the frozen scorer, not a ceiling. On the isolated switch, mean absolute mapping error across all first-stage commands fell from .089/.060 to .076/.052 (identity .072/.084). More than half the initial commands saturate. At maximum command all drives coincide. This limits evidence from that movement. No learning of exploratory actions demonstrated.

The 16-state GRU takes unsigned first-command and displacement pairs. The second variant expands each event before recurrence. Both are trained on random continuous commands and changes, then frozen. The candidate scores use predicted motion divided by predicted full-scale motion, an explicit assumption. This is static actuator nonlinearity before the original linear joint. Neither real sensors nor joint friction were tested. The viewer receives the effective command after the nonlinear drive. State updates use first movements only. No switch flag is supplied. Evaluation uses the pulse-free motor and appearance networks from [the preceding setup](../no_calibration/README.md).

    python -m experiments.actuator
    python -m experiments.response_net
    python -m experiments.nonlinear 11000
    python -m experiments.nonlinear_report results/nonlinear/nl11.jsonl

Repeat evaluation for 12000 and 13000 and add --expanded to both training and evaluation for enc files. Each tick has two groups, each containing far denominator then far hits for original, learned, exact, unchanged original and unchanged learned. Extra metrics (added after initial joint runs) give predicted and identity errors then maximum-command frequency. The report also prints the initial, early switch, early return and late return windows.
