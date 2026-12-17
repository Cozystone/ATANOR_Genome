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
