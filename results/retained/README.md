# Learned retention — Astra

Preregistered caa1bf6. From the same checkpoints and stage RNG as ../prefix, train one extra logit jointly with the visual pair network. All prior sufficient statistics, including effective count, are multiplied by sigmoid(logit) before adding a completed pair. Training uses strictly lower triangular weights for 12 steps. Deployment uses six scalars per stream padded to 16 for comparison. The deployed decay is constant. This experiment tests a learned time scale, not change detection. No sensor switch flags, resets or travel labels enter that learner. The physics controller still receives true travel in its separate motor pathway and calibration pairs are synthetic views of simulated motion.

Run python -m experiments.prefix_geometry first to create the common draws and cumulative controls. Run python -m experiments.prefix_geometry --learn. Repeat the ../orders physics panel with --retained added to trust_run and shift_report. Run python -m experiments.shift_report --order-test --retained to verify control counts, retention and the cumulative comparison. Viewer follows forward candidate. Lanes in travel_stats are raw forward/reverse, candidate forward/reverse. Each stores sums of squared travel, travel times estimate, and squared error. Gain is the origin-constrained regression slope and NRMSE is relative to travel RMS. Lanes execute their own actions, so motion distributions can differ.

Seed | Forward retention | Reverse retention
---|---:|---:
1 | .89387 | .88775
2 | .89319 | .88708

## Results

Worst-order hidden contact changes in percentage points. Windows begin at reach 96 (shifted) and 160 (returned). Same historical panel reused during development. These cells are related and do not constitute independent replications.

Task | Body | vs raw 96 | vs raw 160 | vs cumulative 96 | vs cumulative 160
---|---|---:|---:|---:|---:
Joint | Spring | +5.67 | +6.71 | +3.39 | +15.01
Joint | Slide | +5.48 | +5.32 | +5.84 | +16.06
Old | Spring | +5.84 | +7.53 | +23.37 | +20.37
Old | Slide | +5.75 | +6.69 | +20.54 | +19.47
Old | Rigid | +7.05 | +8.05 | +26.18 | +19.54

Joint gain 4/4, old noninferiority 6/6. Retention and calibration pass 10/10. Historical entry progress passes 8/10, missing both joint spring windows. Keep as candidate only. Joint relative RMS error .136–.179 vs .324–.477 raw. Max candidate order gap 1.01 percentage points. The comparison with cumulative changes both the time scale and the visual weights learned alongside it. This does not establish that learning the rate beats an arbitrary fixed decay. Next test on fresh streams, isolate decay at evaluation and measure remaining dependence on the privileged motor channel.
