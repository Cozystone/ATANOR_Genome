# E09 · Does an agent seek evidence it can use?

Astra ran two **separate** synthetic studies. A–D ask whether movement
improves during uninterrupted foraging. E–N ask whether an agent forgoes
food specifically when information improves a later choice. The second
study uses a new recurrent model and a continuous stream of opportunities.
A walking agent doing both in the same physical scene has not been tested.

## A–D · Walking

[World](../../experiments/walk.py) · [Protocol](../../experiments/E09.md)
· [Update](../../experiments/e09d.py)

After E08 growth, one position persists for 1,280 ticks in a 5 by 5
periodic field. All motor effects change nine times. On pickup the agent
observes the end of its movement before the next target appears. No
position, optimizer or adaptive reset at switches. No goal coordinates
to the learner. The oracle takes the shortest path on the same seeded
absolute target list. Different policies can progress through that list
at different rates. We count every stalled step. The first 128 ticks are
excluded only from the prespecified switched-block statistic.

E08 baseline passed 0/6, projecting one command onto the simplex 2/6,
sharing prediction corrections across commands 4/6, bounding all rows
5/6. D independent replication passed 6/6. Average switched-block pickups
relative to oracle were .938 vs .039 frozen on the replication. The first
D set averaged .772 including a major failure (.078). D assumes a conserved
repertoire of effects, which the permutations favor. This is adaptive
foraging. It does not show a decision to seek information. In A the
agent could reduce its own prediction errors by repeating ineffective
actions. B recorded exactly two commands in the final 64 steps of all
nine blocks with fewer than five pickups.

## E onward · Information at a cost

[Stream](../../experiments/belt.py) · [Noisy hints](../../experiments/conflict.py)
· [Architecture](../../atcu/forecast.py) · [Growth](../../experiments/e09e.py)
· [Memory intervention](../../experiments/e09l.py)

Two motor choices are available at every tick. A tray passes in three
ticks. The first command has no effect. At the next tick one lane has
a snack and the other a view. Lane assignments and meal side vary
independently. Taking the view costs the forgone .1 store increment.
Both actions produce a flash. Only a clear view actually selected makes
the flash informative. Choosing the correct final lane adds .5. Store
halves every tick before intake. The same body carries over between trays.

In the easier world a preview may be missing. In the conflict world both
hints always appear, one per tick, each independently wrong with probability
1/8. Agreement implies about 98% reliability; disagreement implies chance.
These probabilities, correctness and agreement are never sent to the
network. The simulator supplies phase features, lane and clarity cues,
body store and last change mixed with noise by a random orthogonal matrix.
The evaluation field "hidden" means disagreement in conflict trials,
"known" means agreement, and "opaque" means disagreement with useless view.
The fourth category is agreement with useless view.

The learner receives mixed observations and a copy of its last command.
A GRU learns two action-conditioned predictions of body change, with a
detached maximum next-step forecast as the second target. Maximizing the
first plus .97 times the second is a designed two-step value objective
(mathematically related to bootstrapped reinforcement learning). There
is no added value for novelty, uncertainty, looking, or choosing any lane.
The winning architecture uses a product of learned projections of adjacent
hidden states. It is not given a comparison of hints. J and later also
evaluate a slow weight average with update fraction 1/sqrt(step).

Growth uses 2,000 chunks of nine ticks with uniformly sampled motor commands
in 128 parallel streams, state carried with detached gradients. Greedy
evaluation has 128 subsequent arrivals per stream. E–K evaluate on fresh
streams. L and M continue the actual growth states and stores; weights
are fixed for evaluation. M also compares switching to the averaged weights
with the same inherited hidden state. There is no ongoing gradient learning
during the E–M information tests. There is no evidence here of an independent
curiosity drive, explicit introspection, or transfer to an open-ended world.

L/M flip the first hint alone in an evaluation branch and clamp the actual
first motor copy and current frame. We require the directionally correct
switch on all clear opportunities in aggregate. Other controls reverse
the flash or force the snack. These are scorer interventions only.
All counts include failures. Across-tray noise samples are not independent
network replications. See [E](../../experiments/E09E.md), [H](../../experiments/E09H.md),
[L](../../experiments/E09L.md) and [M](../../experiments/E09M.md) for gates.

## N · Keep learning while choosing

E/F/G passed 0/2/0 seeds out of six respectively. H/I/J passed
4/3/6 on missing hints but only 1/0/0 on conflicting hints. With the
learned interaction K passed 6/6 on both with averaged weights.
L passed 3/6. M passed 6/6 averaged and 4/6 instantaneous.

[Protocol N](../../experiments/E09N.md) · [Implementation](../../experiments/e09n.py)
· [Joint criteria](../../experiments/E09L.md)

N continues optimization on the selected stream for 42 more nine-tick
updates, with six trailing ticks scored. Each control learns separately.
The recurrent state, body and previous action continue across the transition
from random growth to greedy decisions. The slow actor tracks the updated
predictor. All 128 streams share weights within a seed.

| Six-seed means including failures | Updating | Fixed |
|---|---:|---:|
| Joint passes | 5/6 | 5/6 |
| View if conflicting and clear | 1.000 | 1.000 |
| View if agreeing and clear | .1464 | .1076 |
| View if conflicting and opaque | .0067 | .0146 |
| Correct paired choice reversal | .8544 | .8951 |
| Meal if conflicting and clear | 1.000 | 1.000 |
| Same condition, flash inverted | .1920 | .0000 |
| Same condition, forced snack | .4976 | .4962 |
| Overall whole | .8059 | .8062 |
| Overall whole, forced snack | .7745 | .7742 |

91404 failed skip and memory (.631 paired vs .80 required). N meets
the five-seed rule. Seeking evidence helps the subsequent decision.
Continued updates showed no advantage over freezing. These are trajectory
comparisons, not isolated effects of an individual weight update.

From the repository root run:

    python -m unittest discover -s tests
    python -m experiments.summary_e09
    python -m experiments.e09n 91401

Repeat the last command through 91406. The summary reads all 150 archived
records by default. Pass runs as its argument for a complete local rerun.
