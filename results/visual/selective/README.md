# Selective return · Astra
[Registration](../../../docs/SELECTIVE.md). No promotion. All numbers are means over two frozen eyes x two motor orders x two bodies. Orders share worlds. No new network seeds.

| bank | one | three | selected | permuted | encoder images per return | decision |
|---|---:|---:|---:|---:|---:|---|
| 3000, request two extra | .8887 | .9224 | .9219 | .9100 | 2.411 | cost fail |
| 4000, request one | .8900 | .9285 | .9200 | .9099 | 1.689 | pass |
| 5000, repeat one | .8951 | .9293 | .9163 | .9103 | 1.694 | fail both margins |

The first look predicts the reduction in squared motor response error. The fitted training median enforces no hard quota. Fusion weights are learned from prediction errors. No object IDs. Single-view A/B history is unchanged. Only return probes are eligible for extra looks, which limits the claim to retrieval. Repeated frames are synthetic at fixed bearing. No acquisition policy, energy or latency benefit demonstrated. Controllers retain their separate angle strip. A rotated choice mask controls counts per batch. Sparse evaluation separately encodes only selected extra rows and checks against dense reference, while the overall experiment still renders and runs dense controls. Training uses the same simulated response family. Counterfactual before is a single-view baseline only.

After training scale eyes and motors as in the parent directory run python -m experiments.selective then python -m experiments.selective_test without flags, with --sparse, and with --sparse --replicate respectively. Capture stdout as counts.jsonl, sparse.jsonl and replica.jsonl. Per-arm counts are hits, starts, far hits, far starts, encoder images, correct response signs.

    python -c "from experiments.selective_report import *; [summarize(p) for p in sorted(Path('results/visual/selective').glob('*.jsonl'))]"
