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
