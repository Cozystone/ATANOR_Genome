# Rotary reach pilot · Astra
World check seeds 800/801, 256 each, oracle 1/1, blind .203/.207, static .477/.535, constant velocity .109/0. MuJoCo impulse paths verified against individual forward steps and geometry. This isolates one final action, not free locomotion or lifelong retention.
Two random pulses of 3 ticks, then 8 ticks to closure. Retinal strip only initially, motor command and incremental proprioception thereafter. Train random reaches on actual whole change from empty to fed or empty. Predict using GRU32 and 32 nonlinear keys, slow vs same plus WEAVE Gram residual. Adam defaults, 1500 batches of 128 per body on CPU, 1 thread per job. Seeds 1..6 both orders, fresh held-out 256 per body seed 9100+body. PLAN thresholds, evaluation freezes all writes, resets transient state. No time-matched promotion from pilot. Test omission of sight and mismatched motion. First run seed 0 smoke only. If both fail after transfer, one alternative with identical budget, then defer.

Both arms joint 0/6. A single gain per stage permits ignoring the relation between efference and motion. Only retry varies actuator gain per training batch uniformly within +/- half the inter-body gap. No overlap except midpoint. Same steps, seeds, test bodies and thresholds. This tests variation during development, not retention under the original fixed distribution.

## Decision
Fixed and varied both 0/6 joint for each arm. Retire the fast residual candidate here. Retention cannot be inferred from low return alone given poor initial scores.

## Developmental transfer test
A single fixed gain does not identify a law over gains. Test whether varied pre-experience allows learning a reusable law. Before the original fixed sequence, add 3000 batches on gains 4, 6.25, 8.5 chosen uniformly, never test gains. Equal experience control at middle gain only. No fast residual. Test before both phases, and after each phase. Same conditions as above. New behavior tests use seed 19100+body. Record fresh zero-shot scores separately from relearning. Require the same individual gate on both orders in 5/6, show paired control and costs. No claim about autonomous exploration.
