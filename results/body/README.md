# Body research / storage-matched robot eye prediction

Astra. [Protocol](../../experiments/body_compare.md). The port was
already known to lose to copy. These are exploratory comparisons on
two private Isaac recordings, not an external leaderboard or a test
of lifelong retention. Six initializations of each architecture on
the same streams. The port reproduces the E17 predictions by MSE.
Read before update. MSE lower is better.

| Recording | Copy | GRU | E17 port | Fast read muted (post hoc) |
|---|---:|---:|---:|---:|
| Episode | .00075311 | .00085139 | .00138562 | .00165742 |
| Bouts | .00026630 | .00027253 | .00086622 | .00086601 |

GRU won over the port in 6/6 on each recording. The port passed 0/6.
Muting fast output helped in 0/6 then 3/6. It changes subsequent
gradients as well. No evidence to blame the fast pathway alone.

Both use current and previous 8x6 RGB information and seven motor
channels, one detached step, Adam defaults and a residual prediction.
Persistent tensor bytes after update were 280340 (port) vs 278484
(GRU), including gradients, history, buffers and Adam. Neither peak
process memory nor equal FLOPs. Mean of per-seed p95 milliseconds for
forecast and update was 1.465 vs .905 then 1.410 vs .873. CPU, one
thread per run and six concurrent runs, Python 3.13.12, torch 2.11.0.
This is offline timing. A deployment test must also count missed frames.

Recompute from committed summaries with python -m experiments.body_report.
For S from 17001 through 17006, local recordings required for reruns:

    python -m experiments.body_compare S eye_episode.npz eye_bouts.npz
    python -m experiments.body_compare S --mute eye_episode.npz eye_bouts.npz

Future independent test: release a redistributable generator with motor
issue, joint and exposure timestamps. Lock unseen bodies and lighting.
Score motion-sensitive prediction against copy and GRU, then separately
test retention on disjoint A probes after B, reversal recovery and
closed-loop behavior. Do not tune on these two recordings or claim
structural development from fixed-width gates.
