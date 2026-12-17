# Motor transfer without target receptor training · Astra
[Preregistration](../../docs/TERMINAL.md). Same task and count layout as [picture](../picture). Macro means over two trained seeds x two arms. Evaluation spans 192 separate reaches per life with shared fast weights. Selection is evaluated against a separate gate.

| development | pulse reference | selected far | worst cell | first return | shifted | motor |
|---|---:|---:|---:|---:|---:|---|
| original | .721 | .638 | .578 | .661 | .152 | fail |
| final direct | .933 | .829 | .730 | .857 | .167 | fail |
| final factored | .696 | .627 | .535 | .667 | .167 | fail |
| last two direct | .994 | .888 | .868 | .945 | .195 | pass |
| last two, fresh worlds | .994 | .889 | .876 | .969 | .197 | pass |

The initial predictor learned from random continuations. Final direct continued on the model's chosen first and second actions. Factored used the same events but a newly initialized head. The extension trains the last two predictors with one sampled command and one chosen by the network. The visual motor encoder and first command head are unchanged; pulse reference tests assert equality of the frozen features and commands. The design adds 2 x 4000 updates and lacks a matched extra random-training baseline. It does not isolate curriculum from compute. No target angle loss, best-action labels or search in the learner. Simulation supplies contact, exact displacement and a noiseless pretrial response during motor development. Appearance learning and the hand-specified three-stage action interface remain. One joint, synthetic grayscale, recentered arm. No demonstration of unrestricted self-motion or real sensing.

Viewing failed both times. Fresh selected .8894 vs matched .8840, always two .8949. Logical images 1.541. Fresh worlds use the same weights. First return uses one trial per life. The special pulse reference does not enter the 192-reach run.

After picture setup run:

    python -m experiments.terminal
    python -m experiments.terminal_run direct 7000
    python -m experiments.terminal_run factor 7000
    python -m experiments.terminal --extend
    python -m experiments.terminal_run extend 7000
    python -m experiments.terminal_run extend 8000

Evaluation stdout files correspond to d, f, e7000 and e8000 respectively. Read each using python -m experiments.picture_report results/terminal/e8000.jsonl with the appropriate file.
