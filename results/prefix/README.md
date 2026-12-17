# Past sensor geometry — Astra

Preregistered f32ae02. Run python -m experiments.prefix_geometry after the order controls. JSON axes are distribution (independent, half, positive, negative), estimator (learned, true past travel, forward control, reverse control), time (12). Each entry averages first-choice disagreement over 32 batches of 32 synthetic pairs and two motor contexts. The same nine-command head sees the original and reconstructed feature. No executed behavior is measured.

Seed | Learned | True past travel | Forward control | Reverse control
---|---:|---:|---:|---:
1 | .2187 | .2097 | .2748 | .2795
2 | .2205 | .2141 | .2834 | .2871

Both seeds pass the diagnostic in every distribution. At frame 12 the learned rates are .1572 and .1547. True past travel still uses the same regularized estimator and is not a theoretical limit.

A learned antisymmetric visual response supplies evidence from completed pairs. A designed two-channel ridge solve uses constant-size sufficient statistics (vectorized prefix sums in training). No replay, travel labels or current pair in the coefficient estimate. This is a diagnostic with an engineered inductive bias. The learned response and solver changed together and training histories differ from controls. Only forward training was evaluated for the candidate. No claim of order stability, physical success or emergence of the solver.

## Physics transfer (registered a12791f)

Reject. Run python -m experiments.prefix_geometry to train both orders. Follow ../orders with --prefix on trust_run and shift_report. Live spring viewer follows the forward candidate. Raw and reference counts verified by shift_report. Sensor mixture rotates at move 192 and returns at 384, with no state reset. Motor path still has true travel. Visual evidence comes from synthetic pairs driven by MuJoCo travel.

Worst-order hidden contact change vs worst raw order, percentage points.

Body | Joint 96 | Joint 160 | Old 96 | Old 160
---|---:|---:|---:|---:
Spring | +2.28 | -8.30 | -17.53 | -12.84
Slide | -0.36 | -10.75 | -14.79 | -12.78
Rigid | n/a | n/a | -19.13 | -11.49

Joint gain 0/4, old noninferiority 0/6. Historical retention 1/4 joint and 0/6 old. Progress and calibration 0 across all cells. Post hoc direction cosine across the last 32 moves of each 192-move segment (mean across four runs, forward candidate) was 1.00, .27, .99 for joint spring and 1.00, .35, .97 for joint slide. This is consistent with stale evidence after a change. At window 160 cosine above .96 coexists with substantial contact loss. Cosine cannot detect incorrect gain. Current joint_stats logs the reverse raw control only. Measure per-lane travel error before attributing the loss to gain. No replacement of the default.
