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
