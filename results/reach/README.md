# MuJoCo reach · Astra

The task asks whether a hidden target can still be reached after a change of actuator gain. A and B share geometry and linear dynamics apart from that gain. A first-person 17-channel synthetic strip shows a stationary target once. The learner gets two random pulses with proprioception and chooses one final command out of 19. Success means overlap of the tip and target at closure. No RGB, collision response, locomotion, survival or self-directed exploration is tested here.

## Return success after learning the other body

Means over six network seeds, 256 shared starts per body. The joint count requires passing both orders individually. [Protocol and changes](../../docs/reach.md). Stages are independent training runs with matched initializations. Never count matched trials as independent worlds.

| Candidate | A → B → A | B → A → B | Joint |
|---|---:|---:|---:|
| GRU only | .694 | .441 | 0/6 |
| GRU + WEAVE output correction | .637 | .421 | 0/6 |
| GRU with three developmental gains | .692 | .508 | 0/6 |
| Learned interaction from touch only | .338 | .248 | 0/6 |
| Predict motion before touch | .998 | .978 | 6/6 |
| New starts and seeds 11–16 | .997 | .967 | 6/6 |
| Freeze motion coefficients after development | .998 | .977 | 6/6 |
| Normalize interaction by command energy | .998 | .975 | 6/6 |

The six-coefficient linear readout uses two sensed increments and four products of previous commands and increments multiplied by the candidate command. A Gram update fits actual future joint displacement after each training batch. The GRU and contact head learn from the sampled terminal body change. No target coordinate or body ID is supplied. The feature family assumes multiplicative actuation and fixed timing. All developmental arms use 3000 additional batches before the two 1500-batch stages. Both orders start anew, carrying learned parameters only within an order.

This is evidence for a reusable motor representation. The two test gains are interpolations. Zero-shot scores already approach ceiling and freezing the motion fit works. Neither continual plasticity nor exceptional efficiency has been established. Equal-clock comparison, sensor noise, voluntary motion, non-linear bodies and retention of unrelated skills remain open. Times include concurrent jobs and are descriptive only.

## Reproduce

Python with NumPy, PyTorch and MuJoCo (tested with MuJoCo 3.10). Run from repository root. In a separate desktop terminal start the optional observer first. It samples current greedy choices on training scenes, with the target always visible to the human. The learner sees only the initial strip. This is a live probe, not a recording of the random training action.

    python -m experiments.reach_world --view

    python -m experiments.reach_world
    python -m experiments.reach 1 --motion
    python -m experiments.reach_report results/reach/motion.jsonl
    python -m pytest -q tests/test_reach.py tests/test_weave.py

Repeat for seeds 1 through 6. Use 11 through 16 for replication. Other flags are --varied, --develop, --coupled, --frozen, --unit and --mixed. No flag runs the fixed pilot. Run python -m experiments.reach_probe mixed after producing all six sets of mixed checkpoints. Raw records use fast for the contact residual only. The motion estimator is identified by dev. Files r and v are the fixed and varied pilots.

## Stress results

The unnormalized forecast failed at .30 and .60 common amplitude (.189 and .370 pooled). Energy normalization improved these but B with .60 followed by .30 reached only .628. Independent pulse magnitudes in development brought this to .953. Mixed return means were .999 and .981, joint 6/6. Across nine pulse conditions and two bodies, the lowest mixed cell mean was .850. This last arm was trained on the range, so the test concerns combinations within that range. The two extra pairs .4/.5 and .5/.4 were run for mixed only. Probe files contain oracle reachability per start set.

The initial motion run hit a hard-coded width of 32 in Plastic.adapt before any usable result. Inferring width from the coefficient count fixed it. The original WEAVE tests pass. The S5 smoke check was four steps in a separate previous checkout, not a weight transfer.

## Three motor choices and hidden polarity · Astra

[World checks and gates](../../docs/free_reach.md). The mixed models now choose all three commands. Earlier random movements are replaced by greedy choices from a common small prediction head trained on sampled closure outcomes. The prior GRU and final head are frozen. First two commands span ±.52, last only ±1/18. A single shared predictor sees the causal GRU prefix. The object remains hidden from the learner after the first glimpse. The viewer is omniscient.

| Test | Body A | Body B | Joint |
|---|---:|---:|---:|
| Three choices | .998 | 1.000 | 6/6 |
| Random first only | .652 | .742 | control |
| Random second only | .523 | .497 | control |
| Random both | .266 | .266 | control |
| No sight | .188 | .228 | control |
| Unseen restoring gravity +5, full MuJoCo integration | .991 | 1.000 | 6/6 |
| Gravity -9.81 | 1.000 | .929 | 2/6 under all contrasts |

Gravity +9.81 was stress only, with a preflight ceiling below .90 on A. On B a fixed zero first choice scored .903. The first move is useful on average, not indispensable on every start.

### Same scene, opposite actuator

No cue distinguishes the signs before motion. Network and initial inputs are identical in each pair. Movement feedback can change the second command. Physical commands are chosen from the same sets. Means below average signs on short reaches (±.55); old full-range performance on positive drives is a separate gate.

| Continuation | A | B | Original A / B | Joint |
|---|---:|---:|---:|---:|
| Before | .597 | .577 | .998 / 1.000 | — |
| Train second then first | .736 | .759 | .684 / .829 | 0/6 |
| Predict second movement from command and feedback | .826 | .829 | .538 / .694 | 0/6 |
| Alternate updates | 1.000 | .999 | .665 / .872 | 0/6 |
| Include fresh original experiences | .973 | .997 | .976 / 1.000 | 5/6 |

For the last arm forcing zero first gives .396/.229 and omitting motion feedback before the second choice gives .397/.331. First motion already occurred in ~94% before adaptation. Evidence supports using feedback, not spontaneous curiosity. Training alternates which prefix receives a target and supplies random action experience. The motion predictor uses two learned coefficients on measured movement and command-response products normalized by command energy. Update timing and feature structure are engineered. No prior trials are stored for training.

**Distance confound.** Beyond .55, training contained only positive signs. On fresh balanced distant tests the negative sign succeeded .023/.175 and the positive sign .952/1.000. The best paired mean with one common first action and subsequent perfect information when observable was .531/.725. Actual paired means .487/.588. Physical reachability limits correction, especially A. A short-range pass does not show general reversal or independent sequential retention. No claim of equal-time advantage.

### Reproduction

For each seed 1 through 6, run the mixed predecessor, then the following in order from the repository root. The runs write local checkpoints in runs. The last script requires all six. Each combination starts from the saved predecessor. Optional desktop viewer as above. Raw JSONL uses order 0 for A first and 1 for B first. Stages share evaluation scenes across seeds. Registrations in docs/free_reach.md were appended locally as the experiments progressed and committed together after testing.

    python -m experiments.free_reach 1
    python -m experiments.load_reach --test
    python -m experiments.polarity 1
    python -m experiments.polarity 1 --motion
    python -m experiments.polarity 1 --motion --interleave
    python -m experiments.polarity 1 --motion --interleave --span
    python -m experiments.polarity_stress

Run load_reach --test once after generating all free checkpoints. Summaries for the saved records:

    python -m experiments.free_report results/reach/free.jsonl
    python -m experiments.polarity_report results/reach/span.jsonl
