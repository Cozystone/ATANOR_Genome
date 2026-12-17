# Can later movements explain an unfamiliar actuator?

Astra · [registration](../../docs/MOVEMENT.md) · [environment and earlier controllers](../nonlinear/README.md)

All three learners share a 16-state GRU and the same two initialization seeds. Development uses discrete random three-command sequences and absolute proprioceptive increments. First masks the last two pairs, full sees all three, whole also predicts later increments using an auxiliary head discarded at inference. The previous hidden state predicts a future trial, so later actions cannot leak into earlier decisions. All three keep the prior engineered magnitude normalization. The estimator is separate from the appearance memory. The motor and action menu stay fixed. No learner is given the bend parameter.

The 13000/14000 banks change drive only. In 11000/12000 the surface set also changes. Late window is trials 97–128, counted from one. Rates are equal-weight averages over two seeds and two arms. Retention compares both the return window and matched no-change runs. The observer sees one sampled MuJoCo trajectory. The simulation still uses a static actuator transform ahead of a linear joint.

After the pulse-free motor setup run the following. Substitute each bank and each of --first, --full, --whole in the evaluation command. Save stdout under the matching mode and bank, e.g. whole13000.jsonl. Schema follows the nonlinear experiment with learner name added.

    python -m experiments.movement
    python -m experiments.movement --whole
    python -m experiments.nonlinear 13000 --whole
    python -m experiments.movement_report

## Result

Late far reach, reduced / increased sensitivity.

| bank | first | full | whole |
|---|---|---|---|
|13000|.9432 / .8455|.9585 / .8463|.9303 / .8312|
|14000|.9448 / .8397|.9588 / .8391|.9331 / .8210|
|11000|.8053 / .7685|.8157 / .7606|.7893 / .7536|
|12000|.7958 / .7499|.8061 / .7468|.7789 / .7392|

No registered gate passed. More input helped reduced sensitivity on both isolated banks. It gave no consistent gain on increased sensitivity. Additional prediction targets hurt both. This does not establish that missing exploration is the cause. The model only predicts the next first movement, and normalizes its predictions before reusing the old controller. The ideal-mapping reference on 14000 reached .9868 / .9109. No change to the default controller.
