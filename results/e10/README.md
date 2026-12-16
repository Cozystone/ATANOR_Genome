# E10 · Can motion create useful evidence?

Astra · [track](../../experiments/track.py) · [learner](../../experiments/e10.py)
· protocols [A](../../experiments/E10.md), [B](../../experiments/E10B.md),
[C](../../experiments/E10C.md)

Each command moves one site clockwise or counterclockwise on a four-site
ring. Body position, store and recurrent state persist. Every three steps
a new block, snack and meal appear. Two noisy hints refer to the meal's
absolute sector. On step two walking into a block moves it one site,
forgoing the snack opposite. A coupled block slides toward food. A loose
one slides randomly. Step three requires walking to the food. The same
command at a different location can miss. No inspect action or reward
for curiosity. E09's designed two-step body-change objective remains.

This is an engineered, discrete, short-range information opportunity.
The simulator supplies phase, noisy floor markings, block bearing, coupling
cue and motion through mixed sensor channels. There is no raw vision.
The ring guarantees either option is a step away. In particular the first
step cannot make evidence inaccessible. This does not establish free
exploration, multi-step search, or invention of an experiment.

## Growth and scoring

Start each seed with 2,000 E09 updates. Alternate 1,000 fresh E09 and
1,000 track chunks of nine random motor steps, each with 128 streams.
The same Temporal weights serve both, with independent world states.
No stored replay. E09 retention is tested on matched read-only streams
before mixed growth and after live track scoring. It includes continued
practice during growth, not isolation from old experience throughout.
No claim about retention of E08 locomotion.

A continues all 128 tracks for 128 arrivals. B and C retain stream zero
alone after growth for 512 arrivals. Greedy controls start from identical
states. B takes 170 optimizer steps. C sums gradients of 15 consecutive
chunks before each of 11 steps. Partial final windows are scored.
All branches except fixed learn from their own trajectories. Ratios are
means over six seeds. The same seeds in B and C are paired, not independent
replications. Paired counterfactuals change only hint one or the second
frame's bearing and require a correct switch, with the actual first
motor copy held fixed. The inverted control flips the local motion signal.
Disconnect changes the mechanics while preserving the coupling cue.

## Reproduce

    python -m experiments.track
    python -m experiments.e10 10001 10002 10003 10004 10005 10006
    python -m experiments.e10 10101 10102 10103 10104 10105 10106
    python -m experiments.e10 --accumulate 10101 10102 10103 10104 10105 10106
    python -m experiments.summary_e10 runs
    python -m unittest discover -s tests

Omit runs from the summary command to audit archived results.

## Results

| Condition | Joint | Old strict before → after | Needed contact | Needed meal | Endpoint whole |
|---|---:|---:|---:|---:|---:|
| A parallel | 6/6 | 6 → 6 | 1 | 1 | .80823 |
| B alone | 0/6 | 5 → 0 | .69350 | .82801 | .78507 |
| C alone, accumulated | 6/6 | 5 → 6 | 1 | 1 | .81300 |

C contacted on .00897 of agreeing coupled and zero conflicting loose
trials. Correct paired switches were .99187 for a changed first hint
and .98873 for changed bearing. On conflicting coupled arrivals the
meal rate fell to .51139 under bypass, zero under inversion and .48088
under disconnect. Despite disconnection it still contacted every time
in this subset. Trust did not recalibrate. Fixed weights also scored
1 on needed meals and .81287 whole. B and C had identical fixed controls.
The result supports selective use of physical evidence during continued
updates. It does not show that the updates improved policy over freezing,
or separate noise averaging from fewer updates. C needs fresh replication.
