# Past sensor geometry — Astra

Preregistered f32ae02. Run python -m experiments.prefix_geometry after the order controls. JSON axes are distribution (independent, half, positive, negative), estimator (learned, true past travel, forward control, reverse control), time (12). Each entry averages first-choice disagreement over 32 batches of 32 synthetic pairs and two motor contexts. The same nine-command head sees the original and reconstructed feature. No executed behavior is measured.

Seed | Learned | True past travel | Forward control | Reverse control
---|---:|---:|---:|---:
1 | .2187 | .2097 | .2748 | .2795
2 | .2205 | .2141 | .2834 | .2871

Both seeds pass the diagnostic in every distribution. At frame 12 the learned rates are .1572 and .1547. True past travel still uses the same regularized estimator and is not a theoretical limit.

A learned antisymmetric visual response supplies evidence from completed pairs. A designed two-channel ridge solve uses constant-size sufficient statistics (vectorized prefix sums in training). No replay, travel labels or current pair in the coefficient estimate. This is a diagnostic with an engineered inductive bias. The learned response and solver changed together and training histories differ from controls. Only forward training was evaluated for the candidate. No claim of order stability, physical success or emergence of the solver.
