# Motor history and transfer · Astra

[Design log](../../docs/temporal.md) · [earlier controller](../continuity)

**Decision**. A learned response forecast can inform a first movement before a predictable change. General temporal induction and durable retention did not pass. The tests are synthetic rotary-arm trials. The hinge resets between targets. The active GRU and online regression remain live across targets in the long tests.

## What changed

The earlier three-command interface makes motor history informative. The earlier four-command interface can collect evidence before a large commitment and had almost no headroom for this question. We keep both. The first controller now predicts the next joint increment under a proposed command. A contact predictor sees the inherited visual state, the predicted response per unit command and resulting movement. It never gets the sign or period. The remaining two movements use frozen predecessor heads. The first choice replaces the previous selection during this experiment. This is not a test of simultaneous retention of every prior capability.

The temporal GRU receives all products of executed commands and measured joint increments within one reach, divided by total command energy. The learned forecast is trained on experienced displacement. The contact network learns from sampled terminal body change. It cannot change the forecast through backpropagation. Development uses original controllers for the preceding observations. The long tests select all movements with the evaluated controller. No online trial archive, sign labels or scripted movements. There is no evidence of deliberate curiosity here.

## Results

- Same last event, different earlier events. Stable versus alternating response was predicted almost perfectly. The preregistered paired gate passed 4/6. Two steps back is an exact shortcut. On repeating pairs (++--) the original forecast was wrong essentially every time on targets 4 through 32.
- Continued training on motifs with lengths 1, 2, 4 and 5 lifted ++-- direction accuracy to .959/.965. The initial paired gate fell to 0/6. A correct direction alone does not imply correct contact.
- On primitive lengths 3 and 6, a lag of six is perfect. They cannot certify general induction even if passed. On the final 16 of 32 reaches, the continued model passed 0/6, raw online correction 1/6, command-normalized correction 2/6 and a two-node expected contact score 4/6. Intervening with the true absolute response was a diagnostic only. Using the learned direction and the empirical root mean square of past response per command instead gave 5/6 and 5/6 on fresh target angles (same seeds and cycles). In the long retest of the original three patterns it passed 6/6 after the first three reaches. This does not repair the original paired gate.
- The modal estimator assumes two symmetric response values of constant magnitude. It derives magnitude from cumulative increment energy over command energy. This is an explicit engineering prior. The online component is recursive ridge regression on a 16-unit GRU, with a dense 16 by 16 inverse per trajectory. The unit variant normalizes by nonzero command amplitude, a problematic assumption under sensor noise. Neither is a discovery of those assumptions by the network.
- Primitive length 7, 126 sequences, 32 targets, final half. Direction .831/.837 and far contact .833/.776 for A/B. **0/6** passed. Sequence phases, target samples and matched seeds are not independent replications. Repeated comparisons used the same 3/6 scenes. The seven test was reserved until after choosing the modal variant.

### Interference over 192 targets

Mean far success across the two bodies, orders and six initializations. The sign schedule is 7 → 3 → 7 with 64 targets per block. The recurrent state and magnitude estimator stay live. Freeze disables only the online correction. Erase clears that correction and inverse immediately before target 129.

| Schedule | 49–64 | 113–128 | 129 only | 129–144 | 177–192 |
|---|---:|---:|---:|---:|---:|
| Switch | .874 | .805 | .515 | .653 | .856 |
| Erase at return | .874 | .805 | .600 | .621 | .850 |
| Freeze from start | .683 | .729 | .595 | .579 | .677 |
| Unchanged seven | .874 | .904 | .907 | .912 | .919 |

The correction helps adaptation but initially carries harmful information across the change. Its final advantage over resetting at return is only .006. The agent is never told boundaries. A changed hidden schedule cannot reliably be identified before any new evidence.

## Reproduction

Generate the previous aware, mixed and span checkpoints first. Run from repository root with the same Python dependencies. The following trains one seed with both prior orders. Repeat for 1 through 6. The optional native viewer runs the first seed directly against MuJoCo feedback.

    python -m experiments.regime_ceiling
    python -m experiments.temporal 1
    python -m experiments.motifs 1
    python -m experiments.temporal_view

Run temporal_long with temporal or motifs as argument, optionally adding --modal to motifs. For held-out 3/6 use experiments.motifs_test with the same first argument and one of no flag, --online, --unit, --oracle, --moments, --modal or --modal --fresh. The oracle flag uses true response magnitude, only for the diagnostic. For seven use experiments.temporal_seven with no argument or one of switch, stay, freeze, erase. Training and tests write JSON lines to standard output. Saved results can be read without retraining.

    python -m experiments.temporal_report results/temporal/paired.jsonl
    python -m experiments.temporal_long results/temporal/retention.jsonl
    python -m experiments.motifs_test results/temporal/fresh.jsonl
    python -m experiments.temporal_summary

Each row in a long record stores the sequence of [hits, far hits, far starts, correct directions] counts, with lag controls appended in the held-out 3/6 files. Stage order and proposals were logged locally before corresponding runs and published together after testing.
