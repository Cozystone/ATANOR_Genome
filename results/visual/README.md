# Visual return · Astra

[Protocol](../../docs/VISUAL_RETURN.md). Means over 24 cells. Far contact on new goals after conflicting experiences, before any return writes.

| Eye | A | B | Return | Erase | Shift | Response sign | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | .781 | .659 | .681 | .439 | .497 | .721 | 0/6 |
| Frame standardized | .943 | .927 | .924 | .439 | .485 | .981 | 6/6 |
| Same weights, independent banks | .946 | .925 | .924 | .460 | .493 | .981 | 5/6 |

Seed 1 missed the fresh test in two cells. Raw and standardized use matched initialization. Each image contains a translated, grid-aligned 4x4 texture, exactly the first convolution width. Contrast normalization is engineered. The eye learns from synthetic unit pulse responses in ordered paired batches, then freezes. Only the fast response fit and energy adapt during reaching. The angular input remains separate. No proof of spontaneous gaze, learned spatial localization from raw pixels alone, or real camera transfer.

## Creator transfer

[Screen](../../docs/CREATOR_EYE.md). The old RetinaGPU runs unmodified via a hash-checked local public Git object. No old checkpoint, preference, or relief. RGB channels identical, peak channels ignored. The original plan mentioned costs but this screen does not measure latency. On unaligned 192x192 scenes, sign accuracy was 1191/1536 for the outer full frame and 1021/1536 for equal fusion of five scales. 0/6. This comparison changes image formation and uses unit pulses, so do not compare its percentages directly with far reach. The first run reset gaze to center before each return probe (center.txt). The corrected run clones the gaze boundary by restoring the original tensors before each return probe (retina.txt). Columns are seed, outer hits, fusion hits, total. Keep adapter for development only.

## Reproduce

Use [motor checkpoints](../temporal/README.md) and CUDA. Run python -m experiments.eye with and without --standard. Run python -m experiments.visual_return N for seeds 1 through 6 first without flags, then --standard, then --standard --fresh. Concatenate each set of six stdout files as counts.jsonl, standard.jsonl and fresh.jsonl respectively. Counts follow [surface](../surface/README.md). Report columns are seed, trained A/B/return/erase/shift/sign means, random-eye return and passing cells.

    python -c "from experiments.visual_report import *; [report(list(map(json.loads,p.open()))) for p in sorted(Path('results/visual').glob('*.jsonl'))]"
    python -m experiments.creator_eye ../ATANOR-release
    python -m experiments.creator_eye ../ATANOR-release --center

The final two commands require a local clone of Cozystone/ATANOR_The-Creator containing cc49e270. No public release of private checkpoints.

## Variable scale transfer · Astra

[Registration and screen counts](../../docs/SCALE_EYE.md). Learned multiscale fusion failed both incremental comparisons. A separate full-frame reach follow-up retained .878 far contact vs .453 erased and .464 shifted. All eight cells lost more than .05 from late A (.956 average), so the registered motor result is **0/8**. Scale, grid alignment and image formation differ from the 12x12 test. No isolated scale effect established. Trials remain synthetic with separate angular inputs and frozen slow weights. Native MuJoCo monitored sampled trajectories. Use the same motor checkpoints as above.

    python -m experiments.scale_eye
    python -m experiments.scale_screen ../ATANOR-release
    python -m experiments.scale_reach
    python -m experiments.scale_report

The third command produces scale/counts.jsonl on stdout. The last reads the stored results, printing late A/B, return, erase, shift, sign and pass in seed/order/body order.

## Paired retention and multiple views

[Protocol](../../docs/PAIRED_VIEWS.md). The previous raw counts were reproduced exactly. Far reach on the same return images, using pre-B response weights and the same final response energy, then final weights. Before weights are evaluator-only.

| History views | Return views | Before | After | Original bank |
|---|---|---:|---:|---|
| 1 | 1 | .951 | .878 | 0/8 |
| 3 | 3 | .955 | .927 | 8/8 |
| 3 | 1 | .948 | .874 | diagnostic |
| 1 | 3 | .955 | .918 | diagnostic |

The return-only change recovered 82% of the mean gain. This suggests sensitivity to the current image. It does not prove that stored knowledge is intact. Multiple views are normalized mean features of three synthetic frames at fixed bearing, not autonomous fixation or learned tracking. Cost triples for image processing.

Fresh three-view bank .955 before, .931 after, **6/8, below gate**. Both misses share seed 2 body 0 across orders. Late A 1.0 vs return 227/239 (.94979) fails the original five-point gate even though the paired drop is smaller. Two network seeds only. No threshold changes.

Run python -m experiments.scale_reach --paired with no extra flags (paired), --views (views), --views --fresh (pvfresh), --views --cross (pvhistory), --cross (pvreturn). The cross evaluator changes view count at return only. The network never receives round indices. Save stdout under scale with matching .jsonl names. Run python -m experiments.paired_report for late A/B, paired before, return, erased, shifted, sign accuracy and gate.
