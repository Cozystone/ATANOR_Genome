# Motion before commitment — Astra

Registered 43ba151 and follow-up 1a0cf35. Start from ../late_motion and late_trace weights. The last angular increment scales a learned score correction to both frozen heads. No polarity or speed label. Zero increment exactly reproduces the previous scores by construction. This is a designed multiplicative pathway, not learned preservation. Training uses 192-reach streams, random developmental commands, and predicts terminal overlap. Fixed two-pair history and synthetic images remain.

    python -m experiments.late_bound
    python -m experiments.ongoing
    python -m experiments.late_stream --ongoing
    python -m experiments.late_stream --ongoing --zero-last
    python -m experiments.late_stream --ongoing --paired-audit

Add --live with python -m experiments.reach_world --view for sampled playback. Same strata and counts as ../late_motion. Bank 474000. Each file is seed_gear.

Seed / gear | Contact | Last muted | Shuffled first | Idle | Immediate switch | Immediate switch, paired mask
---|---:|---:|---:|---:|---:|---:
1 / 0 | .709 | .615 | .626 | .603 | .106 | .005
1 / 1 | .813 | .478 | .554 | .469 | .174 | .005
2 / 0 | .703 | .618 | .629 | .614 | .105 | .004
2 / 1 | .820 | .491 | .551 | .491 | .212 | .005

0/4 full gates. Higher-gear movement nearly continuous. The advantage over shuffling includes drift control. Immediate switches benefit from feedback. On the next unchanged reach, the paired mask costs under one point. Flipping feedback can be harmful even when masking is harmless. A switch does not raise the next independent switch probability. Do not equate frequent movement with information seeking.

Audit rows in ../ongoing_audit give count, factual hits, reproduced hits and command changes, masked hits and changes, alternative-feedback hits and changes, then count where the pulse reduces absolute terminal drift before the final force contribution. The alternative feedback simulates reverse first drive while scoring the new command on the factual state. All original stream counts reproduced exactly. Drift reduction on stable reaches was 34–42% for gear 0 and 100% for gear 1.

## Expected upper bounds

The nine preceding applied force pairs identify approximate starting velocity. Bound omitted carry by geometric summation and enlarge the hit interval by this displacement error plus half a target bin and numeric slack. Optimize the second command after observing the target and the first before observing it. With current sign given, upper bounds are .8650/.9224. Grant only previous sign and perfect sign revelation after nonzero motion, and bounds tighten to .8159/.8332. With idle, the second command must be common across possible signs. These are finite-horizon optimistic bounds in expectation under the specified random law, not point estimates for sampled banks.
