# Action differences and shared prediction · Astra

[Registration](../../docs/SPRING.md). Follow [learned contact](../learned_contact/README.md), adding --split-credit during development and evaluation. Save the first evaluation under split/ and add --uncentered for uncentered/ instead of the blind condition. Run python -m experiments.learned_contact_report --split-credit. Bank 26000 reused, two seeds by two gear settings, 128 simulated lives per cell. Scores apply to far targets in full conflict.

Both arms have 6320 trainable parameters and the same 16-float recurrent state. Both see the chosen command, motion and contact. The mean m of frozen candidate features x is available before execution. No outcome for an alternative is supplied. For a given state, the centered logit correction is u·m + v·(x−m). The control is u·m + v·x. Subtracting v from the control's common coefficient reproduces the centered function. Thus the representation capacity matches. At fixed state, the mean correction in the centered arm has zero gradient with respect to the differential projection. The shared GRU still receives both gradients. This does not isolate gradients across time or guarantee improved action ranking. Each training scene supplies a single realized contact from a uniformly sampled first command, as before.

| Body | Late B baseline | Centered | Control | Changed choice centered / control | Return centered |
|---|---:|---:|---:|---:|---:|
| Rigid | .7825 | .7845 | .7870 | .0771 / .0209 | .9317 |
| Spring | .6909 | .7035 | .7071 | .1104 / .0703 | .8856 |
| Slide | .6548 | .6703 | .6672 | .1429 / .1144 | .8590 |

Changed choice compares each arm with its uncorrected first head on that arm's own encountered histories. Centering increases changes, but late success differs by less than .004 in every body vs matched control. Reject attribution and transfer. No equivalence claim. Close first-head-only development for this benchmark. The two later decisions still use frozen conditional heads and only observe motion during each reach.
