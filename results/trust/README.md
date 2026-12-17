# Using recent prediction errors · Astra
[Registered gates](../../docs/TRUST.md) · [continuous environment](../rotor/README.md)

Each row records three groups of seven counts: all far, far items 0–1 and far items 2–3. Each group contains its denominator and six hits: conflict old/new, aligned old/new, partial old/new. The partial environment flips only items 0–1. The learner never sees those indices. Equal means across two vision seeds and two arms, 128 independent simulated lives per cell. Change order and time are fixed in evaluation, varied during synthetic development.

The baseline controls are the same motor with standard WEAVE. The first corrective GRU reads a scalar prediction, leverage and prior predicted and observed motion plus command magnitude. Its ablation clears recurrent state every reach but retains the previous event input. The bound variant adds a GRU that sees the previous 16-dimensional feature vector modulated by the command-oriented prediction error, queried by inner product with the current feature. It also adds capacity. The shuffle control rotates previous feature vectors across lives before modulation. All variants affect readout only. They can change subsequent writes indirectly through their movements. At deployment the motor uses only forecast sign with the existing RMS magnitude estimate. No online learning of slow weights.

After [motor setup](../command_forks/README.md), run:

    python -m experiments.trust
    python -m experiments.trust --bound
    python -m experiments.trust_run 20000
    python -m experiments.trust_run 20000 --ablate
    python -m experiments.trust_run 20000 --bound
    python -m experiments.trust_run 20000 --bound --shuffle
    python -m experiments.trust_report

Repeat ordinary and bound runs on 21000. Synthetic training uses noisy unit features and random commands rather than a camera stream. MuJoCo evaluation uses learned image features with persistent rotor physics. No demonstration of self-directed exploration.

## Decision by Astra

Neither bank met the registered +15 percentage point early conflict gain. Keep the default unchanged. First eight reach rates after the switch follow. Banks reuse training seeds.

Bank | Full baseline / scalar / bound | Aligned baseline / bound | Partial changed baseline / bound | Partial unchanged baseline / bound
---|---|---|---|---
20000 | .2595 / .2976 / .3667 | .7826 / .7567 | .2683 / .3671 | .7877 / .7586
21000 | .2815 / .3167 / .3880 | .7770 / .7592 | .2770 / .3759 | .7752 / .7608

Shuffling previous cues across lives on 20000 reduced bound to .3024 full and .3096 partial changed. Early return fell from .9230 to .9041 and .9249 to .9132. Late return reached .9597 and .9617 versus .9573 and .9593. Binding also adds capacity and command sign information, so its independent contribution remains unresolved.

## Shared dynamics
Run python -m experiments.trust --shared then python -m experiments.trust_run 20000 --shared (repeat 21000 and 20000 --shuffle --shared). Same visual stream, no newborn reflex. Training uses parallel prefix differences for the decay kernel, quadratic in sequence length. Online inference retains one scalar-core state and one visual vector. Correction parameters 1811 vs 3409 in Bound. Basis invariance applies to the correction when both input vectors rotate together.

Full early conflict .2595 to .4067 and .2815 to .4303. Both missed +.15, so do not open 22000. Aligned .7826 to .7648 and .7770 to .7593. Partial changed .2683 to .3856 and .2770 to .3986, unchanged .7877 to .7505 and .7752 to .7556. Early return .9230 to .9073 and .9249 to .9142. Shuffle on 20000 reduced .4067 to .2962. No claim of independent confirmation or real sensor transfer.

## Evidence units
Train and evaluate as Shared replacing --shared by --unit. Both miss +.15 (.2595 to .4028 and .2815 to .4308). Partial changed .2683 to .3933 and .2770 to .4023, unchanged .7877 to .7601 and .7752 to .7684. Shuffle drops .4028 to .3058. Do not adopt.

## Motor frame symmetry · Astra

Train with python -m experiments.trust --frame and run python -m experiments.trust_run 20000 --frame, repeat 21000, 22000 and 20000 --frame --shuffle. Run python -m experiments.trust_report to score. Requires prior study checkpoints. The network predicts response per command, so reversing the signs of both the command and displacement preserves the coefficient. Sign alignment of previous movement and forecast is an explicit inductive bias, not a learned symmetry. At zero command the aligned motion channels discard external drift. Weights, action budget and sensory stream match Shared in size.

Bank | Full early old / frame | Aligned old / frame | Partial changed | Partial unchanged | Early return
---|---|---|---|---|---
20000 | .2595 / .4297 | .7826 / .7698 | .2683 / .4094 | .7877 / .7611 | .9230 / .9030
21000 | .2815 / .4625 | .7770 / .7710 | .2770 / .4116 | .7752 / .7509 | .9249 / .9099
22000 held out | .2848 / .4605 | .7657 / .7576 | .2942 / .4430 | .7815 / .7401 | .9295 / .9115

All three pass the registered bank means. Shuffling prior visual keys on 20000 lowers .4297 to .3132 and fails. The +.15 comparator is the original motor controller, not Shared. Relative to Shared the first two full early gains are .0230 and .0322. Same two training seeds and two bodies across banks. All 12 cells improved full early reach, 9/12 by at least .15. Five cells lost more than .05 on partial unchanged (worst .077). Not an all-body guarantee. The fresh bank uses the same odd motor family. Do not infer spontaneous exploration, real camera transfer or learned compensation for asymmetric actuators.

## Directional transfer on 23000
See docs/DIRECTIONAL.md for preregistration. Run python -m experiments.trust_run 23000 with --frame --asymmetric (directional), --frame --ceiling (ordinary), --shared --asymmetric (directional_shared). Save stdout under those names with .jsonl extension. Use python -m experiments.trust_report and python -m experiments.directional_report. The latter verifies equal pre-switch histories by counts and equal baseline counts across candidate runs. Its first local draft accidentally compared candidate columns, corrected to denominator and baseline columns before publication. No world rerun.

All three meet the paired adaptation gates. Frame on directional drive early full conflict .2583 to .4261, partial changed .2484 to .4087, unchanged .7678 to .7522. Early return .9229 to .9090. Late full .8707 vs ordinary .8519 passes execution. Late cells .8804/.8298/.9024/.8702 in seed then body order. Feasible in 14564/14606 far B attempts for directional frame, no exclusions. Shared also passes (.4091 early and .8657 late), so no evidence that command alignment is necessary. Recombination of known nonlinear curves breaks odd magnitude symmetry but preserves response sign. The task does not require recovery from direction-specific sign changes or autonomous target discovery.

## One-tick latency and mixed development · Astra
See docs/LATENCY.md. Run python -m experiments.trust_run 24000 --frame with --lag or --ceiling for delay and instant respectively. Train python -m experiments.terminal --extend --causal --curved --mixed then repeat both runs with --mixed, saving to mixed_delay and mixed_instant. Use python -m experiments.latency_report and python -m experiments.trust_report. Mixed changes both old and candidate execution heads in those files. Compare the same candidate column across files to isolate training exposure.

Frozen delayed failed TRUST and execution. Late far B .5749 vs instant .8459. Delayed success still physically possible at start / after action one / after two / achieved: .9981 / .8006 / .6813 / .5749. Mixed .9979 / .7996 / .7556 / .7371. Most recovery is in the later decisions. Instant late fell to .6876. Early delayed improved .2703 to .3646 but instant fell .4325 to .3566. Reject mixed. Keep original weights. The comparison changes training distribution from the same starting checkpoint. It shows a tradeoff, not sequential forgetting. Heads two and three see only current reach evidence. Small immediate gain and delayed onset can be ambiguous at the first observation. Test information from earlier reaches before increasing capacity.

## Motor history arbitration
Run python -m experiments.motor_history, then repeat the latency runs with --history and separately --history --unpaired instead of --mixed (history_ and unpaired_ prefixes). Both controls receive their own history in evaluation. The latter was trained with a cyclic reassignment across independent 16-reach blocks. No action labels. Model includes both sets of downstream heads and extra GRU capacity.

Late lag .7367 vs shuffled .7368, instant .6885 vs shuffled .6888. Both history criteria fail. Keep the original. Post hoc python -m experiments.motor_history --audit over 128 fresh batches: on immediate random actions mean BCE across second/third heads favors mixed for both seeds (.4541 vs .4755 and .4786 vs .5203), despite worse instant closed-loop behavior in the original comparison (.6876 vs .8459). Second head dominates this discrepancy, third alone favors original on immediate motion. On delayed random actions both heads favor mixed. This is evidence of objective/distribution mismatch, not proof that prior motion is uninformative. The audit samples training-like blocks from rest and is not a matched estimate of closed-loop prediction error.

## Executed continuations
Train python -m experiments.motor_history --executed then repeat 24000 delay and instant with --frame --executed (executed_) and add --unpaired (crossed_). Only one continuation is physically observed per training example. The GRU predicts two contact probabilities from previous completed motions, without seeing the current target. Argmax selects an entire continuation. This is a designed two-option choice. Both action candidates were separately trained. It also changes the prediction objective relative to the earlier random-pulse comparison.

During B on the fully conflicting stream, mixed choice frequency .8192 delayed vs .1364 instant. Crossed .9922 vs .9917. Late delayed .7161 vs crossed .7363, instant .8222 vs .6873. Early delayed .2793 vs .3635. Instant retained within .03 of original at all registered windows. Reject both combined gate and delayed history advantage. The controlled result supports history-sensitive choice, not better delayed performance. Equal-weight mean of both late environments .7692 vs crossed .7118 is descriptive only.

## Delayed-only capacity check
Run python -m experiments.terminal --extend --causal --curved --delayed-only then python -m experiments.trust_run 24000 --frame --lag --delayed-only (slow_delay). Late .7600 vs .7371 mixed, gain .0229 below .05. Initial A .4059 and late return .4126. Reject specialization, do not expand the option set. Same training from rest and unchanged first head. Low performance on instant dynamics does not demonstrate sequential forgetting. TRUST passes for executed_instant and fails for executed_delay and slow_delay.

## Single conditioned execution network
Train python -m experiments.terminal --causal --extend --curved --mixed --conditioned. Test python -m experiments.trust_run 24000 --frame --conditioned with --lag or --ceiling for conditioned_delay and conditioned_instant. Repeat with --zero for zero_ files. Run --swap with --lag or no lag flag (omit --ceiling) for swap_ files. Run python -m experiments.latency_report. All comparisons use the same two seeds and two bodies, development trajectories start at rest, evaluation continuous. No new independent bank.

16-unit GRUCell observes each completed command/displacement triplet. Its output modulates hidden preactivations in the shared second and third contact heads. No expert selection or regime labels. Late delayed .7477 vs .5749 frozen and .7371 mixed. Late instant .7813 vs .8459 frozen and .6876 mixed. Late lag cells .6892/.7584/.7864/.7569. Zeroing just this state reduced late rates to .6562/.6186. State gate passes, execution and retention fail. Do not adopt. The zero control alone cannot establish specificity.

Matched opposite-latency state replacement during B yielded .7274 delayed and .6997 instant. Delayed losses by seed/body were -.0308, .0216, -.0127, .1031. Instant losses .0882, .0431, .1255, .0695. Specificity failed the two-sided .05 criterion. Both own-context TRUST tests failed. State transplant is a diagnostic only, with a temporary donor trace never used in ordinary evaluation or training. Check whether persistent sign within each development block encourages reliance on a feature that changes across evaluation objects.

## Breaking sign persistence
Train as conditioned with --reflect. Evaluate with --frame --conditioned --reflect and either --lag or --ceiling, add --zero for reflectzero. Training only relabels past command polarity, with a separate generator. Late lag .7368 vs .7477 previous, instant .7762 vs .7813. Zero .6584 and .6158. Both TRUST screens failed. Reject this augmentation. It does not rule out other distribution shifts. Prior conditioned first-action feasibility .3983 early and .8014 late, leaving little room for later decisions alone.

## All three contact predictions
Same commands as conditioned with --all-steps. Save allsteps_ and allzero_ (add --zero). Delayed late .7583 vs .6940 zero, early .3679. Instant late .7348 vs .8459 original. Execution and zero-state gates pass but retention fails. First-step late feasible .8086 vs .8014, +.0072 below .05. Both TRUST tests fail. Reject this path. Same 24000 bank, no independent confirmation. First action saw its own terminal outcome only, so support for alternatives remains limited. Loss on the first prefix also changes gradients reaching the shared context.

## Sequential exposure
See docs/SEQUENTIAL.md. Train python -m experiments.terminal --causal --extend --curved --continue-motor for seq_curved, add --delayed-only for seq_slow or --mixed --conditioned for seq_conditioned, additionally --protect for seq_protected. Evaluate with python -m experiments.trust_run 24000 --frame --continue-motor and respective branch flags (omit --mixed for conditioned), --ceiling for instant or --lag for delay. Run python -m experiments.sequential_report and python -m experiments.trust_report. Optimizer reset in every continuation. Protected first batch had no trainable path before observing history. Initial backward failed, fixed by observing that batch without an update (3999 optimizer steps, 4000 batches). Verified all original tensors identical in protected, 12 changed tensors only in heads 1 and 2 for the others. Both context arms add 3328 parameters.

Late instant old .8459, continued instant .8524, delayed-only .4703. Delayed late .5749 to .7598. Sequential behavioral loss confirmed. After mixed continuation, updating shared weights gave .8264 instant / .7549 delayed while frozen old weights gave .8001 / .7296. Neither passes joint gate. Updating passes instant retention but delay gap .0715 exceeds .05. Freezing weights alone does not preserve behavior under modulation. No confirmation bank opened.

Weight interventions: python -m experiments.trust_run 24000 --frame --transplant 1 (or 2), with --lag or --ceiling. Instant old / second alone / final alone / both .8459 / .4697 / .7598 / .4703. Interaction +.0867. Averaging both insertion orders attributes -.3329 to second and -.0428 to final, about 89% to second, dominant in all four cells. Delayed .5749 / .6756 / .6662 / .7598, interaction -.0071, contributions +.0971 / +.0877. Localization passes only for the specified behavioral loss. Swapping modules changes downstream trajectories and the decomposition is not a unique account of synaptic causes. TRUST on both conditioned continuations passed instant and failed delayed.

## Evidence-weighted retention
Repeat seq_conditioned with --retain for train and evaluation. Add --uniform to both for mean weight. Selective instant / delay late .8153 / .7529, uniform .8176 / .7440, previous .8264 / .7549. Selectivity and joint gates fail. Both pass instant TRUST only. Reject and leave 25000 closed. Both use two frozen prior heads in training, discarded at inference.

## Temporal proprioception
Repeat seq_conditioned with --ticks, add --pool to training and evaluation for control. Scores from python -m experiments.sequential_report. Late instant / delay .8193 / .7649 vs .8031 / .7593 pooled. Weaker condition benefit .0056 misses .02. Instant early .4003 vs reference .4325 loses .0322; late gap .0544 exceeds .05. All four TRUST screens failed. Late delayed .7519/.7605/.7959/.7514, all cells above .75 but no joint pass. No 25000 confirmation. Training observations use motion from rest whereas the continuous test carries inertia and last command. This tests completed motion history only, not feedback within the ongoing reach.

## Within-reach feedback
Train as seq_conditioned with --within. Evaluate with --within on seq_conditioned commands. Add --pool to both for withinpool, or only --flatten in evaluation for flatten. Instant / delayed late .8141 / .7688, pooled .8152 / .7593, flatten .8612 / .6936. Joint fails (instant loss .0318), weaker-body timing gain .0095 below .02. TRUST passes instant for within and flatten only. Reliance on temporal structure is bidirectional in impact. No claim of uniform benefit.

## Continuous block development
Repeat within and withinpool with --carry for training and evaluation (seq_carry and seq_carrypool). Initial velocity and previous command are plant-only. Impulse basis test against continuous MuJoCo at float64, actual training float32. Newly drawn blocks start at rest every 16 reaches. Late instant / delayed .8130 / .7666 vs pooled .7988 / .7537. Difference on weaker timing .0129 below .02. Instant loss .0329 exceeds .03. TRUST passes only seq_carry_instant. Reject both, leave 25000 closed. Within-reach results from rest .8141 / .7688 were similar. Training at rest alone is an insufficient explanation. Timing dependence is not equivalent to robust gains.

## Frozen compliant transfer
Run python -m experiments.trust_run 26000 --frame with --ceiling (rigid), --spring (spring), --spring --linear (slide). Model flags: old none, context --continue-motor --conditioned, within adds --within. Save transfer_MODEL_BODY.jsonl. Native viewer python -m experiments.reach_world --view --spring (add --linear for slide). Run python -m experiments.spring_report and python -m experiments.trust_report. Frozen means no gradient updates, online controller state still changes.

Model | Rigid late | Spring late | Slide late | Spring late return | Slide late return
---|---|---|---|---|---
Original | .8394 | .5200 | .3404 | .5908 | .4362
Context | .8195 | .7421 | .5784 | .8841 | .7272
Within | .8108 | .7656 | .5592 | .8801 | .6812

Both continued models pass the relative advantage gate and neither passes absolute transfer. All late B goals reachable from actual starts. TRUST passed only original rigid. Late return restores the original surface physics while retaining the same compliant body. Controller training exposure differs between original and continued models; gains cannot be uniquely attributed to recurrent state. Within vs context does not show a uniform benefit. These are one-dimensional tip tasks, not arbitrary body adaptation. The slide also changes system inertia and the endpoint distance metric, so this is not a controlled estimate of geometry alone.

## Varied development under reversals · Astra
Frozen seq_varied, bank 26000. Each plant present from the start. Two seeds x two gains x 128 lives, 64 reaches per phase A/B/A. Far full-conflict contact rates, equal cell means.

| Plant | Early B | Late B | Late return | Late B minus context |
|---|---:|---:|---:|---:|
| Rigid | .3774 | .7825 | .9347 | -.0370 |
| Sprung rotor | .3347 | .6909 | .8761 | -.0512 |
| Slide | .3104 | .6548 | .8610 | +.0764 |

All three fail TRUST. SPRING and the variation-specific gate fail. Keep context as comparator. Fixed-response handoff bank 27000 does not measure this reversal. On positive-curvature late slide attempts pooled across cells, forecast polarity agreement was .8733, but agreement with displacement relative to command was .7293. Inertia can confound feedback. See ../passive_audit for an intervention.

Run python -m experiments.trust_run 26000 --frame --continue-motor --conditioned --varied --audit-motion with one of --ceiling, --spring, --spring --linear. Score with python -m experiments.spring_report and python -m experiments.trust_report.

## First command coverage · Astra
Add --coverage to the seq_varied training command and to the three varied evaluation commands above. Save transfer_coverage_BODY.jsonl. Both seeds retained every shared tensor exactly. Only initial.weight and initial.bias are new (1088 parameters). During development the first command is sampled uniformly and the two later commands are greedy. Fit the first modulation using final overlap. No random override at evaluation. Extra 4000 updates. See docs/SPRING.md and python -m experiments.spring_report.

| Plant | Early B | Late B | Late return | Late B delta | Mean absolute first command before / after |
|---|---:|---:|---:|---:|---:|
| Rigid | .3832 | .7902 | .9333 | +.0077 | .5182 / .5073 |
| Sprung rotor | .3274 | .7012 | .8812 | +.0103 | .5087 / .5010 |
| Slide | .3172 | .6682 | .8483 | +.0134 | .4935 / .4850 |

Commands pooled across late B far full-conflict attempts. Rates equal-weight cells. Coverage and transfer gates fail. Small reductions in command magnitude and endpoint error do not establish uncertainty-sensitive action. Frozen weights do not guarantee behavioral retention. Rejected two malformed launches (single option passed as characters, caught by plant and feasibility checks), reran with explicit flags. Same bank, exploratory only.
