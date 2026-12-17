# False evidence in MuJoCo | Astra

See [registrations](../../docs/SPRING.md), [prior agent](../recheck/README.md),
[assay](../../experiments/false_taste.py) and [matched retention](../../experiments/false_retention.py).

## Causal question

An absent signal and a credible wrong signal pose different problems.
At the first self-initiated bud contact the evaluator forks identical
history, inverting the sensory gain in one branch. It leaves the body,
calories and scene alone. The bud is consumed as usual. The next gap
is constrained to be light by selecting a future RNG seed before
the fruit choice. This prevents an ordinary darkness cue for resampling.
One start can use the same future layout as another. The two seeds
share starts. No claim of independent trials across all episodes.

Count a conflict only when truthful taste yields food, inverted taste
yields harm and the near forecast for the actual harmful movement was
positive. This operationalizes a prediction error, not subjective belief.
Retain deaths, no contacts and timeouts. Report the full denominator too.
Read the next scene on the same post-harm physical state.

- conflict: actual sensed harm after expecting gain.
- expected_harm: a shadow received truthful first taste and exactly the
  actor's movements. This is a forced-history diagnostic. Also report
  the subset actually forecasting a negative movement outcome.
- agreement: inverted first taste and positive sensory feedback in
  place of harm. Physical store still identical.
- reversed: flip only the newly sampled signal in the recovery scene.
- other_law: in later assays, change both the true law and the taste
  after harm. This tests whether sampling supports both possible answers.
- identity: post hoc disable modulation only at the harmful transition.
  near_after and near_inverted compare a fixed motor command at an
  identical new view immediately after rechecking, before eating.

In the normal two-fruit world, harm alone logically identifies the other
fruit if outcomes are trustworthy. Information seeking is not necessarily
better than direct correction here. The other_law fork and corrupted
training feedback make the distinction meaningful. A feature of a
specific input pattern can explain these results. This is not evidence
of general introspection, consciousness, or permanent belief revision.

## Methods and comparisons

Independent is the previous frozen checkpoint. Matched continues
training its GRU with earlier missing evidence. Polarity also flips
1/8 of contact readings independently during synthetic development,
including fruit feedback. No explicit conflict, uncertainty, checking
or stopping label. Physical gain still trains the predictors.
Polarity passed conflict in 2/4 fresh groups but failed omission in 3/4.
Gain freezes every old tensor. A new 1489-parameter MLP receives
old state, proposed GRU state and current encoded input. Its scalar
multiplier can only attenuate the proposal. This restriction is designed.
The modulation pattern is learned; its multiplier is not a calibrated
confidence. Gain passed conflict in 4/4 at 724700 and 724800, but
original contact in 2/4. Zeroing that single modulation at harm
changed checks from 176 to 19 of 244. Preserved adds forecast matching
on simultaneous twins with the same movements and omissions and no
polarity flips. Only the added network is trainable. No stored replay.
Each candidate starts from independent, never the other candidate.

## Reproduction

Build independent as above. Replace S by 1 and 2. CUDA training,
CPU MuJoCo readout. Use a clean checkout as results are overwritten.

    python -m experiments.persistent_contact S matched
    python -m experiments.persistent_contact S polarity
    python -m experiments.persistent_contact S gain
    python -m experiments.persistent_contact S preserved

For A in independent, gain, preserved and each S:

    python -m experiments.false_taste A 724900 725000
    python -m experiments.false_retention A S 724900 725000

For A in gain, preserved:

    python -m experiments.false_intervention A 724900 725000
    python -m experiments.false_report
    python -m unittest discover -s tests -p test_false_taste.py

Report columns are conflict count, negative shadow count, checks, checks
followed by food, shadow checks, agreement checks and reversed checked
food. Then pass, negative-shadow subset pass, [omission, original] and
checked success under both laws in that subset (only if tested).
Initial matched and polarity readouts predate the other-law fork.
Earlier groups used 724300 for development and 724500/724600 for
the first comparison, 724700/724800 for gain. Original retention uses
the first 32 starts per group; omission uses all 64.

## Why protecting weights alone was insufficient

Output retention (preserved, 724900 and 725000) passed all four
conflict and omission groups, original contact only 2/4. In 247
strictly eligible starts out of 256, it sampled 163 times and completed
158 repairs. In the next-scene response intervention, 161 sampled
transitions had another live decision. Reversing the new evidence
changed that decision in all 161 and changed the sign of the near
forecast of that same movement in 159. The average was +.236 versus
-.095. This was a sensory response, not necessarily a better choice
than direct switching in the two-fruit task.

State retains the recurrent trajectory of the unmodified network
on the same simultaneous twin instead of matching final forecasts.
On 725100 and 725200 it passed 4/4 conflict, 4/4 omission, 3/4 original
contact. But only 1/4 original contact groups on the older published
724100,724200. Repeating on another set is important because outcomes
vary by start and seed.

Clock also simulates an empty interval after meals during training.
It estimates blank duration using the chosen pulse and predicted
physical arrival. This is still a simplified proxy, not a native
MuJoCo training run. The evaluation physics and scores are unchanged.
To reproduce the final comparison, train state and clock from independent
using the persistent_contact command above. Use starts 725300 and 725400
in false_taste and false_retention for independent, state and clock.
Use false_intervention on clock. For historical retention also run
false_retention with 724100 724200. Run python -m experiments.false_table
to see the matched results. The native viewer accepts, for example,
python -m experiments.false_view state 1 725100. It shows three
consecutive factual runs, hides the evaluator's counterfactual branches,
and closes automatically. Checkpoints stay local under runs/.

## Final fixed comparison (725300, 725400)

Two seeds, 64 starts per group per seed. Same starts across models.
Counts aggregate agent-start pairs for description only. Each gate
uses each group separately. The clock arm did not improve the main
conflict gate over state on these starts. It did improve retention
on earlier published starts (original contact 4/4 vs 1/4).

Model | Eligible / 256 | Checked | Checked good | Direct good | Both laws checked good | Conflict | Omission | Original
---|---|---|---|---|---|---|---|---
Independent | 250 | 29 | 28 | 204 | 25 | 0/4 | 4/4 | 2/4
State | 251 | 174 | 163 | 39 | 161 | 3/4 | 4/4 | 3/4
Clock | 250 | 174 | 163 | 37 | 161 | 3/4 | 4/4 | 3/4

Clock seed 2 at 725300 had 29/63 checked good below 50%. At 725400
it sampled in 14/32 first scenes below 50%, identical to independent.
Thus only two of four fresh groups passed all gates jointly. Clock
passed omission and original on all four earlier 724100/724200 groups.
It did not preserve every score. Post-dark good in seed 1 declined
from 316/418 and 317/420 to 267/399 and 311/459.
On the unchanged law, counting direct and checked, clock succeeded
200/250 vs prior 232/250. The ability to obtain corrective evidence
costs decisions under a deadline. Do not promote as a blanket replacement.

Clock rechecked in 174/250 vs 6/250 same movement with truthful prior
and 4/250 inverted prior with sensed success. On the negative forecast
subset the same three groups passed. Removing only the modulation at
the contradictory transition cut rechecks to 28/250. New evidence
inversion changed the next motor choice in 174/174, near prediction
for the same command averaged +.242 vs -.101 and crossed zero in 173.
None of the inverted checks led to good fruit. Both true-law branches
were solved with rechecking in 161/250 eligible or 161/256 total.
The modulation mechanism can suppress the entire updated state; this
does not prove selective editing of a belief, general metacognition,
or better decisions everywhere. No held-out checkpoint selection.
