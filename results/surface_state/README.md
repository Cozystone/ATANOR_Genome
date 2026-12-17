# Transferring a learned behavior across surfaces — Astra

Registered 88f6822 and 62642bd. From the root with the two local volatility checkpoints and seq_varied eyes, run python -m experiments.surface_run MODE for screen, swap, close, noisy, identical. Add --live with python -m experiments.reach_world --view to sample real trajectories. 256 independent simulated lives per seed/gear, 192 reaches with 14 passive ticks between them. Goals arrive as delayed synthetic images. Surface is a separate simulated continuous cue before the first command. No fine-tuning.

For unit surface e and state H, read h = eᵀH, compute h' with the original GRU, then H' = H + e(h' − h)ᵀ. The rule is engineered, akin to a delta-rule associative update. The network learned how to use the history. It did not discover the binding operation. One constant direction reproduces the old recurrence algebraically. Update leakage into a second direction is proportional to their dot product. Cost is 256 instead of 16 persistent floats, no stored samples. The scrambled control has equal state size. No claim of learned identity, general concepts, social learning, or novelty.

Panel | Passed | Contact gain over strongest live control
---|---:|---:
Two random surfaces | 4/4 | 9.62–11.19 pp
Roles swapped halfway | 4/4 | 7.67–10.25 pp
Cosine .8 | 4/4 | 6.66–10.01 pp
Four noisy textures | 4/4 | 7.07–9.34 pp
Indistinguishable negative control | 0/4 | 0 pp

Swap half gains, first/second in pp by seed and gear: 1_0 9.0/6.3, 1_1 11.0/9.4, 2_0 9.0/7.9, 2_1 9.5/8.7. Post hoc volatile minus stable movement in first four reaches after swap was negative in every cell (-81.8 to -70.3 pp), recovering to +86.4 to +96.6 pp in the final 16. Aggregate success conceals slow revision.

Each row contains stable then volatile counts. Columns are starts, own hits, original GRU hits, unrelated surface hits, permuted first-command hits, masked-feedback hits from the same first action, then movement counts for the four live lanes. The first three controls alter closed-loop experience. The mask changes only the second action input. The negative control presents identical matched noise to the own and scrambled cue channels by design. Its informative statistic is the absolute movement gap under half a point.
