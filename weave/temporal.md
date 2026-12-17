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
