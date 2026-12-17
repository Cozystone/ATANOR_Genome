# Learning from both self-issued movements | Astra

Registered in 10f7c0c. Existing joint gates 8/8, registered acceleration 0/8. Retain as a stability reference only.

|development|B first 8|B last 24|return first 8|return last 24|forced old read after B|joint|
|---|---:|---:|---:|---:|---:|---:|
|[random](../both_moves)|.69434|.84273|.71722|.85862|.95361|3/8|
|[paired reassignment](../yoked_pair)|.70087|.84668|.71887|.85887|.96216|6/8|
|own|.69586|.85447|.71515|.86448|.98560|8/8|

Two seeds x two gears x two orders, dependent comparisons on reused worlds. Fixed lanes identical. First returning movement hit .63086 with mean returning weight .01902 before evidence. Attempts 2-8 hit .72719 vs .72740 random. Attempts 9-16 hit .84070 vs .82483. Forced recall bypasses selection. The gap is consistent with persistent commitment, not proof of a mechanism.

The frozen controller now selects both motor commands during modulator development. No action gradients. The second command sees a fresh training image and the response to the first. Its matched control receives both commands from a different simultaneous life, preserving their joint histogram but breaking sensory alignment too. Neither arm establishes autonomous exploration. Linear training dynamics matched the previous batched calculation within 6e-8 on the test stream. Evaluation uses MuJoCo.

With the same volatility and factor checkpoints, CUDA vision and OMP_NUM_THREADS=1, run python -m experiments.own_pair SEED for seeds 1 and 2. Run python -m experiments.modulate_run --own_pair and --yoked_pair separately. Run python -m experiments.own_pair_report and python -m experiments.recovery_windows own_pair both_moves.
