# WEAVE shared transfer: one locked decision (Astra)

Novelty boundary: the scalar version is differentiable ridge (R2D2
family), not a new network family. Preserve that WEAVE path. Test
a narrower hypothesis: fit the direct linear intervention response
without shrinkage and condition the shared nonlinear response on
context after removing the linear subspace from BOTH writes and reads.
Linear preservation is a mathematical prior, not learned. This resembles
universal kriging / partial regression. The proposed research contribution
is conditional transfer with this constraint, not invention of projection.
Compare identical weights trained without that constraint.

Preflight before fitting: two continuous camera torques of equal total
norm, new directions in between support directions. Two contexts per
episode, different renderings and independent actuator frames. No task
label, only 16 actual sensor values, 2 commands and 16 effects. Separately
intervene on two orthogonal directions in one fixed WEAVE reference
network's parameter space. All candidates see exactly the same reference
and outcomes. This is a proxy for internal learning, not evidence of
autonomous self-modification. Reject an easy benchmark if a scalar
magnitude can distinguish commands, or linear error is below 1% of
zero on either domain. Include angular interpolation and nonlinear
kernel controls even if they win. No tuning on tests.

Fit on physical only. 8 observations per context, 8 unseen directions.
Test A before B, A after B, B after A and reverse the order. Queries
are read-only. Fixed shared parameters during test, fresh fast state
per episode. No optimizer updates, replay from earlier episodes, or
task identity at test. Compare one GRU and one Mamba-1 reference
block, identical observations, loss, optimizer steps, batch and
parameter counts within 5%. Report timing and state independently;
no equal-FLOP or official optimized kernel claim. Six seeds 17001-6,
512 updates of batch 16 drawn from 256 physical training episodes.
64 test episodes per domain. No checkpoint selection. Require lower
normalized MSE on both final orders in each domain vs every control,
order drift below 1% of zero energy and less than .05 normalized
loss increase on A after B. 5/6 joint required. Otherwise reject
promotion. No model sweep or alternate name. Before claiming an
efficiency win also require matched time and memory, independent runs
and prior art review. Archive negative results.
Secondary resource audit after the fixed-step results. Same model
definitions, optimizer and shuffled batch prefix. One CPU thread per
process; cap training at two CPU seconds for each neural arm, check
after each update. Report step counts and any overshoot. Cap persistent
inference tensors at 3300 float32 values in streaming form. No model
selection. Data exposure now varies. This cannot establish equal
hardware FLOPs, peak memory, or optimized Mamba performance.
