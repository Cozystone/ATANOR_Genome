# Early motor feedback · Astra

[Local registration and follow-ups](../../docs/feedback.md) · [preceding models](../continuity)

A hidden actuator reversal is unobservable before the first command. We let the same inherited arm observe one joint increment earlier. The old command durations are 3,3,8 ticks and the alternative uses 1,2,3,8. Both take 14 ticks. The extra decision and shorter response latency are engineered. The agent gets one synthetic retinal glimpse, no polarity label. The first two commands are learned from new sampled reaches. The final two reuse frozen span weights. The aware GRU supplies prior activity. The new physical predictor learns two coefficients mapping measured displacement and the normalized interaction of command, feedback and next command to predicted cumulative displacement.

## 64 consecutive targets

Every target uses the evaluated model. The arm recenters each time. Only recurrent activity persists. The old path uses validated linear impulse responses. Both new paths use batched MuJoCo integration between decisions. Test sequences are shared across all twelve continuations (six seeds times two orders). These means are descriptive, not joint passes.

| Body | Controller | Stable full | Far at reversal | Far one target later |
|---|---|---:|---:|---:|
| A | Old | .979 | .023 | .926 |
| A | Trace | .922 | .832 | .826 |
| A | Persistent | .963 | .706 | .906 |
| B | Old | .974 | .239 | .944 |
| B | Trace | .936 | .881 | .893 |
| B | Persistent | .938 | .796 | .885 |

In long.jsonl each row stores counts by initial, reversal, one later and remaining targets. Each group stores hits, starts, far hits and far starts. Reversals are at 5,18,29,53. The agent receives no schedule. The old controller can use all three ticks in its first movement. Trace trains with independent response signs. Persistent retains the prior sign with probability 15/16 during training.

## Paired gate

Far reaction success on an unannounced change, and number of seeds passing **all** criteria under both predecessor orders and bodies. Every pair starts from the predecessor controller reaching the previous target. Test signs are balanced.

| Model | A | B | Joint |
|---|---:|---:|---:|
| Original three choices | .042 | .225 | reference |
| Shared head | .538 | .661 | 0/6 |
| Separate stages with learned movement prediction | .844 | .889 | 3/6 |
| Add sensed displacement (trace) | .849 | .889 | 2/6 |
| Retrained with commands instead of sensed and forecast movements | .479 | .608 | 0/6 |
| Persistent | .722 | .820 | 2/6 |
| Trace, fresh starts | .797 | .896 | 0/6 |

No model cleared the five-seed gate. Earlier feedback helps on reversals but can cost stable performance. A fixed +.13 first pulse on trace reached .870/.703 far across balanced signs versus .852/.888 learned. No evidence of superior selective exploration on both bodies. When the first movement or its feedback is zero, physical features collapse and the second decision breaks a tie by array order. Omission alone therefore overstates the effect. Use the retrained control too. The physical family includes an explicit normalized product and separate temporal heads. These are structural assumptions. The masked control uses equal neural dimensions with raw commands, so it tests the whole representation change.

The direct audit matched the accelerated choices and hit flags on 49,152 fresh unloaded current reaches (24,576 distinct order/seed/body/target/history combinations each crossed with two current signs). With additional restoring gravity +5, far reversal scores were .652/.974. This is one rotational joint and a synthetic sensor, not real wearable validation. All gates recorded locally before their runs and published together.

## Run

First regenerate mixed, span and aware checkpoints as described in the previous studies. Use Python with NumPy, PyTorch and MuJoCo. Run from the repository root. For each seed 1 to 6 use the following commands, substituting the seed. No network downloads.

    python -m experiments.feedback
    python -m experiments.feedback 1
    python -m experiments.feedback 1 --physical
    python -m experiments.feedback 1 --physical --trace
    python -m experiments.feedback 1 --physical --trace --masked
    python -m experiments.feedback 1 --physical --trace --persistent
    python -m experiments.feedback_long 1

The native desktop viewer uses seed 1 order 0 for a live 24-target run. It chooses each command after the preceding physical response. The observer always sees the target. The controller sees it only initially.

    python -m experiments.feedback_view
    python -m experiments.feedback_audit trace_physical_feedback
    python -m experiments.feedback_audit trace_physical_feedback --fresh
    python -m experiments.feedback_report results/feedback/trace.jsonl results/feedback/fresh.jsonl
