# Picture-driven motor development · Astra
[Protocol](../../docs/PICTURE_TOUCH.md). Synthetic 128-square scenes pooled to 16 square. Both arms are driven by an impulse table, with final sphere contact. A single image is available before movement. The first command depends on that image and a forecast from fast weights. Later commands depend on the same image, issued commands and resulting sensory displacements. Each stage chooses the candidate with highest predicted terminal touch. No target receptor or bearing is an input or training target. The Strip class is reused as a randomly initialized CNN with a 17-wide output. Its old supervised weights are never loaded. The two eye/reader systems for adapting to sign still use earlier pulse development. The initial response used in motor training and upper-reference trials is the drive coefficient, equivalent to an exact noiseless calibration pulse. That privilege is removed in the 192-reach evaluation. This is not autonomous lifelong learning from an unstructured sensor stream.

One network per seed learns both arms from simultaneous random sampling, no order comparison. Matched worlds, different development samples across designs. The shifted control changes only the motor image. Each JSON line contains seed, body, reference far hits and denominator, then rows of far starts, requests, five overall hits and five far hits (selected, matched, one, two, shifted). Reuse the appearance and reader setup from [selective](../visual/selective). Train with python -m experiments.picture_touch then evaluate with python -m experiments.picture_run. Add --shared to both commands for the movement model. Capture stdout from evaluation only.

    python -m experiments.picture_report results/picture/direct.jsonl
    python -m experiments.picture_report results/picture/shared.jsonl

| Model | measured pulse | selected far | shifted | first return |
|---|---:|---:|---:|---:|
| direct | .721 | .638 | .152 | .661 |
| shared | .696 | .620 | .168 | .667 |

Both failed both gates. Lower performance than the previous supervised reference is descriptive only. Development, control architecture, and test worlds changed.

Post hoc feasibility diagnostic (python -m experiments.picture_prefix). Columns in prefix.txt are design, seed, body, far denominator, feasible after first, feasible after second, actual. Exhaustive remaining-action search is evaluation only. In the measured-pulse direct arm, 7318/7325 remained feasible after the first command, 6918/7325 after the second, 5277/7325 reached. Thus the largest observed loss is at the final choice in that diagnostic. This does not show the last head alone caused it. The sensory state may fail to distinguish close endpoints and earlier choices may leave only one viable option.
