# Selective movement under delayed sight — Astra

Registrations 78080bc, c16d471, 6aca7df. Stage 2 component only. Run from the repository root with local seq_varied checkpoints. For native playback run python -m experiments.reach_world --view and append --live to evaluation commands.

    python -m experiments.self_motion --late
    python -m experiments.self_motion_report --late
    python -m experiments.self_motion_report --late --fresh
    python -m experiments.late_stream
    python -m experiments.late_stream --brake
    python -m experiments.late_trace
    python -m experiments.late_stream --trace
    python -m experiments.self_motion_report --late --fresh --trace

## Rested screen

Same contact predictor protocol as ../self_motion, with a shared absolute impulse budget (3 ticks at .13 or zero, remaining budget divided over 11 ticks). Initial image withheld from first choice. Delayed image shows the original target, not a refreshed relative position. Target range depends on gear. No action labels, uncertainty bonus or explicit agreement input. Two supplied prior command/response pairs, 1/8 independent prior polarity error, balanced agreement/conflict in evaluation. A first movement can reveal polarity but also displaces the arm before target side is seen. Forced movement upper bounds .793/.712 from rest vs idle .98 on agreement and .50 in conflict. See tests/test_self_motion.py.

4/4 passed and 4/4 repeated on fresh scenes with the same weights. In ../late_fresh, all moved on conflict and none on agreement. Negating the second prior response alone switched movement from zero to one. Conflict contact .702–.794, agreement .978–.982. Equal-count shuffled first commands across both conditions lost 12.44–13.06 percentage points of balanced contact. This advantage is timing, not better pulse direction than passive on conflict alone.

## Continuous transfer

256 lives per seed and gear, 192 reaches each. Last two terminal command and three-tick response pairs supplied through a fixed window. Independent polarity flips each reach with probability .125. Prior pairs are temporally ordered here, unlike training, and the pooled first predictor discards order. Target is generated relative to the starting pose. No controller receives the physical switch flag. Each row in stream JSON has all, just changed, one after change without another change, and stable strata. Each contains count, four hit counts, four move counts in own, matched permutation, idle, masked order. Matched preserves first commands per tick. Masking does not remove terminal history. Brake is a post hoc velocity reset. Trace adds drift during training and replaces the second predictor with one seeing three increments, keeping the first unchanged.

Seed / gear | Sum | Brake | Trace | Any pair feasible | Feasible after trace first
---|---:|---:|---:|---:|---:
1 / 0 | .463 | .863 | .609 | .889 | .727
1 / 1 | .313 | .852 | .484 | .894 | .586
2 / 0 | .538 | .866 | .618 | .889 | .728
2 / 1 | .429 | .853 | .485 | .895 | .585

Continuous 0/4, brake 2/4, trace 0/4. Trace preserves rested performance. Reject promotion. Post hoc possible counts in ../trace_stream enumerate all nine pairs and the three remaining choices at visited starts via a verified linear impulse basis. These are optimistic per-start bounds with hindsight, not attainable policies or global limits. After the actual first command even flawless second commands cannot reach .80 on those states. A future first controller needs access to ongoing motion before commitment. Recheck reachability without future target access and avoid treating the balanced rested prior as the natural transition law.
