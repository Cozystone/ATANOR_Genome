# First-command forks and within-reach transfer · Astra

[Protocol](../../docs/COMMAND_FORKS.md). Two distinct experiments.

1. From the same history after 64 trials, branch on each first command and let the controller complete the reach. Transplant only the updated drive state into the next encounter. Freeze appearance learning for this pair. A hindsight choice could preserve the first contact, rescue a missed next contact and reduce mean absolute movement prediction error in only 10/1024 and 16/1024 trials. Without the error criterion 14 and 23. No-change counterparts both zero. This is a local opportunity test of this controller and this next encounter. It cannot rule out longer-term exploration. No fork labels used in development.
2. Keep first head and motor vision unchanged. Train second and third heads for 4000 additional updates on nonlinear experience using the earlier [terminal schedule](../terminal/README.md). Curvature in [-.5,1.5] fixed during 16-reach development blocks. Test -.65 and 2.5 with no coefficient given to the motor. No movement GRU or candidate remapping in this arm. Realized increments reach the later heads. The benefit may include extra training and exposure to varied drives. No proof of online weight learning or of information-seeking. The first command head is frozen but later trajectories can in principle depend on history. Existing synthetic static actuator, one joint, recentered starts and visual association machinery remain.

Follow the [nonlinear setup](../nonlinear/README.md) and train experiments.movement for the fork controller. Commands from repository root:

    python -m experiments.command_forks 13000
    python -m experiments.command_forks 14000
    python -m experiments.terminal --causal --extend --curved
    python -m experiments.nonlinear 15000 --curved
    python -m experiments.fork_report

Save fork stdout as cfBANK.jsonl. Counts are starts, current and next factual hits, available rescues, joint rescues, mean actual error and hindsight minimum. Repeat nonlinear evaluation on banks 11000 through 16000 at intervals of 1000. Save as curveBANK.jsonl. Same row schema as nonlinear, with direct continuation in learned slots. Mapping error columns are identity references here. Report columns original, continuation, exact mapping reference. Rows reduced and increased sensitivity. Reference uses original motor, not an upper bound. Late B uses reaches 97–128, equal means over two seeds and two arms.

All six banks passed the within-reach criterion. Fresh 15000 (body only) .9598 → .9669 and .8303 → .8792. Fresh 16000 (body and surface change) .8085 → .8225 and .7591 → .8085. Maximum fresh fixed/return loss .0008. The earlier five-point-per-bend adaptation gate remains unmet. These are fresh scenes with the same two motor seeds.
