# Rotary reach pilot · Astra
World check seeds 800/801, 256 each, oracle 1/1, blind .203/.207, static .477/.535, constant velocity .109/0. MuJoCo impulse paths verified against individual forward steps and geometry. This isolates one final action, not free locomotion or lifelong retention.
Two random pulses of 3 ticks, then 8 ticks to closure. Retinal strip only initially, motor command and incremental proprioception thereafter. Train random reaches on actual whole change from empty to fed or empty. Predict using GRU32 and 32 nonlinear keys, slow vs same plus WEAVE Gram residual. Adam defaults, 1500 batches of 128 per body on CPU, 1 thread per job. Seeds 1..6 both orders, fresh held-out 256 per body seed 9100+body. PLAN thresholds, evaluation freezes all writes, resets transient state. No time-matched promotion from pilot. Test omission of sight and mismatched motion. First run seed 0 smoke only. If both fail after transfer, one alternative with identical budget, then defer.

Both arms joint 0/6. A single gain per stage permits ignoring the relation between efference and motion. Only retry varies actuator gain per training batch uniformly within +/- half the inter-body gap. No overlap except midpoint. Same steps, seeds, test bodies and thresholds. This tests variation during development, not retention under the original fixed distribution.

## Decision
Fixed and varied both 0/6 joint for each arm. Retire the fast residual candidate here. Retention cannot be inferred from low return alone given poor initial scores.

## Developmental transfer test
A single fixed gain does not identify a law over gains. Test whether varied pre-experience allows learning a reusable law. Before the original fixed sequence, add 3000 batches on gains 4, 6.25, 8.5 chosen uniformly, never test gains. Equal experience control at middle gain only. No fast residual. Test before both phases, and after each phase. Same conditions as above. New behavior tests use seed 19100+body. Record fresh zero-shot scores separately from relearning. Require the same individual gate on both orders in 5/6, show paired control and costs. No claim about autonomous exploration.

## Action representation test
After multi-body development both first bodies exceed 97% but return falls below 70%. Test a motor representation learned from past command and feedback interactions. Replace raw candidate command in the final head by its product with a learned bias-free bilinear form on past commands and proprioception (4 parameters). This explicitly assumes multiplicative dynamics and fixed pulse timing. No true gain, angle, correct action or auxiliary label. Compare to many on identical streams. Same thresholds. Save final weights for testing a withheld pulse magnitude and ablation. This is a structural hypothesis, not evidence of innate circuitry or general protection.

## Learned sensory consequences
Same action interaction family with linear inertia terms. Move fast correction to predicting the next felt joint increment of the executed command. Use only this prediction to represent a candidate action. No future observation at choice. Fit six coefficients by WEAVE Gram updates after action, no replay or cross-stage reset. Train the GRU as before on whole changes. Compare with coupled and raw. Same development and thresholds. Recheck pulse magnitude and time budget before promotion. If it works, test necessary role of changing weights via frozen forecast, and what happens with no varied development.

## Confirmatory checks
Independent initializations 11..16, independent starts 29100/29101, identical training budgets and both orders. Same individual thresholds. Freeze only the six learned motion coefficients after development for seeds 1..6. On saved final weights, independently test both directions with .30 and .60 pulse magnitudes, 256 each (seed 39100+body). Any mean below .80 precludes broad motion generalization. Compare with oracle reachability. Primary criterion stays at .45.

## Scale stress follow-up
Pulse scale changed from .45 to .30 or .60 collapsed transfer. The command-feedback product scales quadratically when both double. Normalize it by command energy. No reference amplitude or gain supplied. Same six seeds and conditions from scratch. Apply existing gate and require each body at each new amplitude >=.80 mean. Independent further challenge at .35/.55 and fresh starts, then different magnitudes within each pair. Explicit linear scaling prior, no claim for nonlinear motors.

## Mixed pulse development
Unit response succeeded at common scales but failed strongest-first (.628 in B). During the initial three-gain development only, draw each magnitude independently from uniform [.25,.65]. No change to later bodies, update count or model. Require same joint gate plus each probe cell >=.80 mean. Add .4/.5 in both orders on fresh starts seed 59100+body. This tests interpolation after exposure, not extrapolation.
