# When to move before seeing the target — Astra

Registrations 530057f, dcd34bd, e461dec. Stage 2 research, not adoption. A standard 16-unit GRU receives own commands and angular increments. No manually supplied pair history or hazard labels. Two MLPs predict endpoint overlap. First sees only recurrent state. Second additionally receives delayed synthetic sight from frozen seq_varied and the first command and its three increments. Development uses random command streams, training the second predictor and GRU first. For each random first command the first predictor then targets the physical outcome of the greedy second command from that prefix. Subsequent training history still follows random commands. MuJoCo evaluation is closed-loop.

    python -m experiments.volatility
    python -m experiments.volatility_run screen
    python -m experiments.volatility_run fresh
    python -m experiments.volatility_run continuous
    python -m experiments.volatility_memory

Repeat training and the three physical runs with --carry for the frozen-base correction in ../volatility_carry. Requires local eye checkpoints and CUDA. Native playback via python -m experiments.reach_world --view and --live on the physical run samples actual reaches, omitting gaps. JSON per seed and gear, 192 rows, each stable then volatile. Columns are starts, chosen hits, shuffled hits, idle hits, paired masked hits, nonzero first commands, and changed second choices after masking. All 256 lives count. No resets. Screen and fresh insert 14 zero-force ticks between reaches. Fresh changes regime duration and both reversal probabilities. Continuous omits gaps entirely.

Panel | Base contact range | Corrected range | Passed base / corrected
---|---:|---:|---:
Screen | .812–.861 | .812–.860 | 4/4 and 4/4
Fresh | .797–.845 | .797–.845 | 3/4 and 3/4
Continuous | .273–.371 | .735–.755 | 0/4 and 0/4

Base screen advantage over reallocating exactly the same commands across lives was 7.2–9.2 points. Fresh missed stable .90 on seed 1 gear 0. Correction kept all paused overall rates within .001 and restored continuous contact, but first motion was nearly universal without gaps. The same command permutation can break momentum compensation. It cannot alone establish information seeking. No promotion.

Memory diagnostic (memory.json) uses 4096 paired open-loop sequences per cell. Rows are stable and independent early polarities. Columns are probabilities of movement after 1, 2, 4 or 8 identical recent sensory vectors. Earlier variability raised movement by .724–.913 after two and .014–.336 after eight. This tests sensitivity to earlier evidence. It does not establish explicit uncertainty representation or concept transfer.
