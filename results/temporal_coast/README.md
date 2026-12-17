# Before a costly meal | Astra

Two trainable networks, same 64 starts per column pair, 1200 MuJoCo ticks.
Counts are survivors per network. Starts are paired across networks.

| volatile | two choices | immediate only | taste masked in world | recurrent reset |
|---|---|---|---|---|
| 720400 fixed burst | 19 / 18 | 15 / 10 | 9 / 9 | 0 / 0 |
| 720400 shorter coast | 31 / 32 | 11 / 17 | 11 / 15 | 0 / 0 |
| 720600 shorter coast | 30 / 25 | 12 / 15 | 11 / 12 | 1 / 0 |

720700 cue experiment natural arm only 21 / 26. Failed 90% survival.
At 720400 shorter coast stable survival 57 / 56 and irrelevant 64 / 64.
Of 823 volatile checks, 596 led to a good meal, 5 to a bad one and 222
had no completed meal. Conditioning on completion inflates 72.4% to 99.2%.

## Causal tests

World masking changes the energy budget. Instead erase only first bud taste
at the recurrent update, keeping actual body, history and world fixed (720500).
Good meal before round ends, unfinished counted as failures, intact vs erased:
39 vs 28 of 45 and 40 vs 24 of 47. Remaining 19 and 17 of 64 starts never
qualified. First subsequent command changed in 19 and 30 pairs.
This supports use of information after contact. It does not explain acquisition.

Dark vs bright neural input at matched transitions before the next meal
(720700) increased checks by 12.0 and 8.5 percentage points in volatile but
17.6 and 14.3 in stable. Natural stable checks per round at 720400 were
.454 and .211 vs volatile .427 and .218. Context selectivity failed.

## Scope and reproduction

One joint, two-channel ring vision, discrete torque pulses, engineered
temporal contrast in bodily sensation and brightness summary. Training
uses synthetic parallel physical outcomes for all 33 commands, one uniform
history continues. Predict sensory features, immediate change of whole and
change including learned continuation. At deployment only forecasts rank
movements. No bud trigger, contact label or exploration bonus. Shortening
passive coast changes timing and opportunity count. The effect of that
change alone is not evidence of reasoning. No general uncertainty claim.

With original volatility and factor checkpoints in runs, CUDA for training,
repeat with seed 2. See docs/SPRING.md for registrations and rejected arms.

    python -c "from experiments.parallel_bodily import train;train(1,True)"
    python -m experiments.temporal_audit 1 --coast --live
    python -c "from experiments.temporal_audit import run;run(1,True,False,comparison='temporal_body')"
    python -m experiments.taste_pair 1
    python -m experiments.cue_effect 1
    python -c "from experiments.parallel_bodily import train;train(1,True,self_feedback=True)"
    python -m experiments.temporal_audit 1 --coast --feedback
