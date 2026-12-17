# WEAVE 01-02 / temporal input revision

Keep the same field, 5x5 support, motor path, loss, streams and original
gates. First add a parallel channel for the last observed change of
each local pixel. Compare to the original with identical shared initial
weights. Second, if clipping to the local convex hull remains a problem,
replace the simplex with signed zero-initialized residual weights and
include the center temporal difference among the weighted values.
Run the signed variant without temporal evidence as a matched ablation.
No pixel motion target, motor identity, hidden feedback or stored examples.

Preflight: fraction of outcomes beyond the 5x5 convex hull, unavoidable
squared error. One and nine steps use only frames i-1,i. Duplicate the
first frame if unavailable. Keep all outcomes, six seeds and identical
assignment of commands. Report separately visual wins vs copy/velocity
and original command gates vs zero, stale and archived GRU (one step).
Require 5/6 on both recordings for each horizon. Development only.
Check nine-step paired MuJoCo gate unchanged with duplicate initial image.
No adoption if any original gate fails.
## Independent moving start test
The original paired scene resets velocity to zero. Use new scenes 81/82.
Create four branches per pose: two equal opposite velocities arriving
at the same image, crossed with opposite torques. Give only a previous
and current image plus command. Train time and signed on one randomly
oriented branch per pose (512); score all four on 128 fresh poses.
Require >80% assignment on BOTH axes, lower MSE than zeroing motion
or command and copy, in 5/6. This is a separate diagnostic, no Isaac
waiver. No free movement or action selection claim.
