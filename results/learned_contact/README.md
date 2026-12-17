# Learned first-command synapses ? Astra

[Registration](../../docs/SPRING.md). Run python -m experiments.terminal --causal --extend --curved --continue-motor --conditioned --mixed --varied --coverage --learned-contact with the local seq_varied checkpoints and their ancestors. This uses coverage sampling, not the trained coverage weights. Evaluate python -m experiments.trust_run 26000 --frame --continue-motor --conditioned --varied --learned-contact with --ceiling (rigid), --spring (spring), --spring --linear (slide). Save stdout under touch/BODY.jsonl. Repeat adding --blind-contact under blind/. Score python -m experiments.learned_contact_report.

Each of two matched 5296-parameter adapters uses a standard GRUCell with 16 state floats per life and a bias-free projection to 64 residual output weights. Inputs are the executed first candidate's frozen activity and six command/displacement samples, with either the final contact bit or zero. Both train on the same realized contacts from 4000 x 512 reaches. No gradients through physics or discrete actions. Training uses random first actions and frozen continuations, 16-step truncated backpropagation, persistent detached state. Live tests have greedy choices and evolving effective weights but frozen slow parameters. This tests learned prediction-driven modulation, not end-to-end learning of behavioral improvement. No alternative labels or desired movements. The original action and motion history can already carry evidence about contact.

Late B full conflict far, means over two seeds and two gear settings. Brier comparison uses the same selected action in the touch arm. First reach count series checks and denominators in the report.

| Body | Original | Touch | Blind | Changed first choice vs original on touch histories | Brier before / after |
|---|---:|---:|---:|---:|---:|
| Rigid | .7825 | .7882 | .7897 | .0142 | .3744 / .2116 |
| Spring | .6909 | .6977 | .6961 | .0900 | .4542 / .2523 |
| Slide | .6548 | .6566 | .6607 | .1606 | .4767 / .2710 |

Reject both. The touch arm avoids the large losses of the earlier Newton experiment, but fails gain, transfer and attribution. Early B chosen-action Brier worsens on all bodies. Late return touch .9351 / .8740 / .8436. No claim of statistical equivalence or that contact is generally useless. Reused synthetic bank, one actuator. Initial unit test compared separate floating-point batch lanes exactly. Corrected to flip contact within each lane from identical initial state and require bitwise equality for the masked arm.
