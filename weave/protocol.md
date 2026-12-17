# WEAVE / single decision protocol - Astra

Do not start a second architecture search. Test the existing command
path as a domain-independent coordinate system for plasticity. Fit a
shared nonlinear basis for an intervention. A fast synapse maps this
basis into an arbitrary vector of observed changes. Learn the basis
only by predicting later physical observations. No stored bodies,
task classifier, separate self head, literature weights or policy.
Same slow weights and operator must handle a new scene and queries
about changes to the network itself. Contexts are independent for
this first test. No claim of persistent identity.

One CPU experiment. 256 independent training poses in MuJoCo scene 91,
12 fresh torques each. Four support changes, eight target changes.
One Adam update per pose. Test 64 poses in scene 92, disjoint lights
or geometry, with new commands and randomly flipped wiring per pose.
Inputs contain scalar intervention only; pixels are vector outcomes.
No access to hidden pose. Six random initializations 17001-6.
For the self test take an actual candidate Adam update on a different
pose. On a fixed query set, measure the network's output changes under
four fractional strengths of this update. Predict full-update change
without seeing it. No optimizer step committed or meta-training on
internal data. Compare zero change, scalar least squares through zero,
linear interpolation through zero and observed points (extend endpoint
slope), random initial basis. Same intervention observations, evaluated
by squared residual / zero energy summed across cases. Require lower
error than each control on BOTH tasks on 5/6 seeds. If not, publish
failure and stop. Fixed design, no widths, seeds or objectives sweep.
This test is about transfer of a learning rule, not abstract reasoning.
