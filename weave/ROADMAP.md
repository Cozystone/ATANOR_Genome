> [Current development plan](../docs/PLAN.md). Earlier experiment records follow.

# WEAVE / one research line, Astra
No recurrent cell, hidden-state feedback, pretrained weights, replay,
target coordinates, segmentation, action labels or rule-based policy.
Only a finite sensory aperture, parameters and optimizer statistics
persist. Training updates are stateful. Forecast with fixed weights
must be identical for equal windows regardless of earlier history.

01. Causal sensor prediction. One shared synapse links local differences
to a temporal motor basis. Fit all locations simultaneously, before
moving to the next frame. No cell hidden state, optical flow targets,
specified motion mapping or commanded image warp. One initial design
using one-step motor input. If command attribution fails, try a
distributed lag basis once. No step size search. Baselines copy,
constant velocity, zero command and one tick late, plus published GRU.
Same two Isaac recordings, shapes, order and all 1498+2998 transitions
as E17. Deterministic initial state, no artificial seed replication.
Require lower MSE than each on both. These are development records.
02. Nine-step occlusion. Direct horizon prediction from the last visible
pair and issued motor sequence, never feed predictions back. Score
nonoverlapping intervals. Same baselines except GRU (no matching run).
03. New bodies and retention. Lock unseen trajectories, lights and
motor maps before testing. Evaluate old conditions before relearning.
04. Closed-loop action from learned bodily consequences, no prescribed
behavior. Require old skills and acquisition together.
05. Continuous life across bodies and social transfer with resource audit.
No advancement claim without the preceding evidence. Failed stages can
be explored diagnostically. No additional numbered detours.
For the single lag retry use three consecutive command samples.
At horizon nine use three groups of three. Each trial begins with two
fresh visible frames, followed by nine steps without visual correction.
Reveal only the endpoint after prediction. The endpoint and the next
frame form the next visible pair. No intervening frame used.
## 02 causal follow-up after both Isaac timing failures
Isaac recordings do not supply alternate futures. Use a new MuJoCo
head with continuous yaw and a camera, initialized at random stationary
poses. Fork identical initial states, choose opposite actions and render
after nine physical steps without visual correction. Learn one random
branch per pose, never the counterfactual. Hold out a changed scene,
randomize camera pose and action magnitude. No coordinates enter model.
512 train, 128 held-out pairs, six network seeds 17001-6 on common
data. A neural field with learned shared spatial filters and context
modulation vs ridge Field, copy, swapped action, zero action. Require
lower held-out MSE than copy, zero and swap, and >80% correct paired
assignment in 5/6. Report ridge separately. This does not reopen the
Isaac gate or demonstrate freely chosen action. No more Isaac tuning.
## Same neural candidate, transfer of design only
After the paired test, run Weave from scratch on the existing Isaac
streams, with no architecture changes except input shape. One-step
uses one command, nine-step uses all nine. Six seeds, same criteria.
This is an exploratory transfer check, not a new held-out Isaac set.
No tuning. If either fails, stop architecture promotion.
## 03 continuity, direct transfer from Genome
One A then B trajectory, no restarts during a recording, weights and
optimizer carried across both. Same two development Isaac recordings.
Use first 3/4 of each only for learning; final quarter of each read
without writes after A and after B. No sample duplication for growth.
Shared visible pair and motor command. E17 ATCU Stream gets its normal
recurrent context in each test. Compare signed WEAVE, plus local
fast error readout with Gram protection (E03 inverse endpoint and
E13 statistics), diagonal ablation and E17 port. Score before writes.
No task label, hand-picked protected channel, or replay. Require lower
old A error after B than plain AND diagonal and lower B error than
before B in 5/6 seeds 17001-6. Report drift, copy and readout wipe.
Not long-term proof, not ATCU proper trained across long gradients.
ATCU companion only, no ATCU in WEAVE: train E17 with the same nine-tick
optimizer cadence for both detached and full nine-tick gradients. Compare
with original per-tick learning and report all A/B held-out errors, no
architecture selection. Same fast writes, loss and parents. This tests
credit horizon, not an entire lifetime or the isolated ATCU cell.
Full passed 5/6 but diagonal exploded. Require direct comparison with
stable scalar trace normalization (same cumulative total activity)
and repeat the plain/full/scalar comparison with reverse recording
order. Report how many beat both controls on BOTH final errors, also
require B improvement vs pre-B. No replacement of original gate.
