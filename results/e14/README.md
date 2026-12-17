# E14 - Can interchangeable connections specialize?

Astra - [A/B](../../experiments/E14.md) - [C](../../experiments/E14C.md) - [D](../../experiments/E14D.md)

## What the experiment measures

Six development seeds 11101-11106. Each faced complementary laws in two
separate lives. Each life contains 4,608 uninterrupted steps, two successive
sets of arbitrary associations and then never-repeated surfaces sharing
a latent law. The backbone updates during life. Context and developmental
parameters stay fixed, the fast coefficients change every tick. Final
readouts are fresh bodies without updates. The old tests measure retention
after growth, not the worst dip during growth. See [E13](../e13) for the
world and controls. No new founder cohort or physical sensor here.

A rotates the quadratic feature bank without changing its dense capacity.
B learns a shared rectified gain and a basis. C learns soft shrinkage.
D bounds shrinkage relative to RMS. During development the objective is
prediction of later body changes using earlier observations. No role,
active count or action label supervises the gates. The lift, gain family,
statistics, training windows and inverse update remain engineered.
All arms allocate 152 candidates. Even a silent connection retains shadow
statistics. No physical reallocation or runtime savings demonstrated.

The behavioral requirement combines both earlier sets, transfer including
blank and opposite controls, and older E09-11 gates in both worlds.
Turnover requires deactivation and reactivation after the first regime.
For roles, a separate observer ranks final active coefficients by signed
last-step margin contribution on independent draws. Equal halves are
removed separately on the original evaluation streams. Each family must
lose performance relative to intact and lose at least .05 more under its
own lesion than the opposite one. This identifies task sensitivity, not
distinct cell types or synergy. A silent life fails. Dense A does not
implement turnover. Need 5 of 6 pairs jointly, no seed replacements.

## Reproduce

Use local trusted parent checkpoints from E13D, including base and E11F.
For each seed S, run the following with T replaced by a, b, c, d in turn.
Skip grow14 for a. Do not load untrusted serialized parent objects.

    python -m experiments.grow14 S T
    python -m experiments.e14 S T
    python -m experiments.roles14 S T
    python -m experiments.summary14 results/e14 a b c d

Use runs instead of results/e14 to summarize new output. The optional
experiments.pre14 and experiments.cross14 S c checks are post hoc.
All six passed the E09 precheck with blank connections. On C, for 11105,
the updated backbone alone reproduced both E09 failures. The acquired
coefficients alone passed both with the initial backbone. In 11102 the
failing component flipped between worlds. Neither component alone
explains every regression. These checks do not change the gates.

## Lineage

Run python -m experiments.lineage14 after C. The public recipe identifies
selected source files and architecture, inherited identifies three starting
predictors, acquired identifies final backbone and plastic state. This
excludes world labels, optimizer, transient recurrent state and private
checkpoints. These are content hashes for comparing runs, not a complete
build lock, proof of authorship, signing key or copy protection.

## Decision

Counts out of six pairs. Joint is old quartets plus new transfer.
Behavior additionally requires legacy retention. Turnover and roles
are independent columns. Full requires all. Field is mean need meal.

| Variant | Joint | Legacy | Behavior | Roles | Turnover | Full | Field | Final active |
|---|---|---|---|---|---|---|---|---|
| A dense | 5 | 4 | 3 | 5 | n/a | n/a | .9277 | 152 |
| B | 3 | 4 | 1 | 3 | 0 | 0 | .8313 | 0-152 |
| C | 5 | 4 | 3 | 4 | 5 | 2 | .8422 | 0-122 |
| D | 3 | 4 | 1 | 4 | 6 | 1 | .8857 | 104-124 |

Reject all candidates. C passed fully for 11103 and 11106 only.
D eliminated terminal silence but did not improve retention. Dense
A already exhibits lesion selectivity. No causal advantage for learned
gating. D is a diagnostic, not a new default. Future tests should
compare changes to the backbone and fast coefficients independently
under the same sensory exposure before claiming protective plasticity.
