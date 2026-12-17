# Free contact | Astra

[Preregistrations and stop rules](../../docs/SPRING.md).
Original ContactWorld MuJoCo dynamics at evaluation. Every live motor
decision, including the first, ranks predicted bodily change over 33
torque bursts. No requested initial sweep, fixed number of queries, wait,
trust, confirmation or stopping labels. The world itself begins blank.
The recurrent state starts empty and continues across scenes. Training
uses a parallel proxy with MuJoCo motor traces, not backpropagation
through MuJoCo. GRU and motor projections trained from scratch. No
previous agent's skills or private-sensing weights are inherited.

## What is designed

Immediate prediction learns uncapped store change. Longer prediction
adds the estimated remaining change until scene disappearance, using a
learned value of the post-action state and simulated terminal boundaries
during training. This is a bootstrapped return-like objective on body
change. It does not use the old nonlinear whole function. There is no
separate curiosity payoff. The simulator computes all candidate sensory
targets and uses hidden physics for generating them. Network inputs are
retina, pooled light and movement-relative change (sum of changes minus
duration times first change). It receives neither regime nor object IDs.
The simulator redraws layouts between bursts, omits timeouts and store
clipping, and approximates the dark transition. Real evaluation keeps
those. The supplied torque library constrains the available movements.

## Read the data

Each file holds 32 starts. Counts in first/dark/light/checked are
[opportunities, bud, positive fruit, positive without bud]. Dark and
light follow a positive fruit. Checked includes every bud even when
time expires. First checked good uses all starts. Dead agents take no
actions. Later opportunities are conditional on reaching them. The
near-only arm can change who reaches them. Do not interpret that contrast
as paired causal evidence. Mask changes only the first bud sensory
feedback. The recent_only fork after a dark return replays the last
movement observation into zero state and runs a physical copy to scene
end. Only eligible forks are counted (both events in one command).
Off-distribution reset may itself affect choices.

Report columns in order, percent or percentage points. Exclamation
marks mean below the registered minimum before rounding.

1. Volatile dark minus light sampling after meals (20).
2. Volatile minus stable dark sampling (15).
3. Volatile minus irrelevant dark sampling (15).
4. First scene volatile sampling (50).
5. Positive fruit after sampling (75).
6. Direct positive fruit on light returns (70).
7. Volatile dark positive advantage over immediate-only (15).
8. First sampled scene success advantage over masked, all starts (15).

## Reproduction

From root with CUDA PyTorch and MuJoCo. Create runs/ if absent. For
each S in 1,2 run the following with S replaced by its number.

    python -m experiments.free_contact S
    python -m experiments.free_assay S
    python -m experiments.free_assay S sym
    python -m experiments.free_assay S var
    python -m experiments.free_assay S symvar
    python -m experiments.free_history S
    python -m experiments.free_assay S history0
    python -m experiments.free_assay S history1
    python -m experiments.free_assay S history1 fresh
    python -m experiments.free_history S bias
    python -m experiments.free_assay S history2
    python -m experiments.free_contact_report
    python -m unittest discover -s tests -p test_free_contact.py

Optional live native view with python -m experiments.free_assay 1 history2 view.
Run in a clean checkout to avoid overwriting results. Original clock
files predate recent_only metadata. Symmetry is diagnostic only and
breaks ties towards least torque. Variable duration uses 16 coast ticks
after torque. History0 and history1 match variable timing and blank
input. Only history1 uses its recurrent state during development action
selection. Both mix in random movements during development. History2
adds a learnable offset per motor projection. No hardware sensor claim.

## Decision

History2 passed all eight registered gates in each 32-start group for
both initializations. Blank scores were all distinct (range .04993 and
.05922); both chose zero torque. This still costs 16 ticks. History1
failed seed 1. History0 was competitive so the necessity of self-selected
development data is unproven. Do not pool for gate decisions.

Seed | Start | Dark-light | Dark-stable | Dark-irrelevant | First | Checked good | Direct light | Over near | Mask cost
---|---|---|---|---|---|---|---|---|---
1 | 723400 | 47 | 43 | 56 | 53 | 89 | 78 | 23 | 62.5
1 | 723500 | 44 | 28 | 52 | 56 | 88 | 80 | 27 | 62.5
2 | 723400 | 55 | 35 | 38 | 97 | 77 | 81 | 18 | 78
2 | 723500 | 49 | 32 | 40 | 100 | 77 | 75 | 19 | 72

In volatile matched dark scenes sampling drops from 295/526 to 38/526
and 291/446 to 108/446 with recent-only state. In stable scenes the
corresponding counts are 148 to 68 of 749 and 245 to 240 of 770.
Earlier experience matters. There is no uniform increase on stable reset.

## Stronger opportunity to repeat (miss)

Run python -m experiments.free_repeat after training. In repeat.txt
each row is intact then masked, each [resampled, direct good]. Null
means no eligible branch. The bud returns exactly where it was, with
physical release required before the next taste. Only the neural input
changes between forks. With intact feedback 55/60 and 59/64 went
directly to good fruit, zero resampled. With first taste masked 8/60
and 6/64 resampled (8/64 and 6/64 across starts), 6/60 and 7/64 went
directly to good fruit. Both miss 15 points. Requiring movement away
and back near the scene deadline limits opportunity. This challenge
cannot by itself separate motor limits from inadequate self-monitoring.
A single disappearing bud in the original cannot test voluntary stopping.
