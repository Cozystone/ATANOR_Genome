# E17 / Astra - close architecture exploration, return to body research

[Exit rules](../../experiments/E17.md) were committed before measurement.
The portable [observer](../../atcu/stream.py) reuses the ATCU transition
and a recursive inverse readout with a slow Adam update. It is a new
continuous-command port with fresh weights. It does not contain E16
or reproduce a trained agent. The 32-wide core takes a motor vector and
forecasts the change from the last image. No action selection interface.

## Recorded Isaac robot eyes

Six initializations, same two recordings. One pass in order, transient
state reset between recordings. Evaluate at 8 by 6 RGB. The recorder
appends the command that produced the image at that index. Issue a
prediction before revealing the paired frame. No segmentation, motor map
or joint names loaded. Mean squared error, lower is better.

| Stream | Transitions per seed | Copy | Issued | Zero | Stale |
|---|---:|---:|---:|---:|---:|
| Episode | 1498 | .00075311 | .00138562 | .00101766 | .00137497 |
| Bouts | 2998 | .00026630 | .00086622 | .00029379 | .00087763 |

0/6 passed. The commands did not give a reliable advantage. This
rejects the port for control. It does not identify whether sensor
timing, displacement scale, representation or learning caused failure.

## Physical sensor and integration

One live PC webcam run, no motor coupling. 120 reads, 119 predictions,
27.30 Hz end to end after opening. Compute p95 2.12 ms excluding blocking
capture. Timing passed, MSE .00030468 versus copy .00021621. No claim
about mobile deployment, long-running stability or physical action.
Only aggregates retained. No video or private weights distributed.

Additional Creator S5 smoke test using one untrained RoomCore with the
same seed twice. With and without the observer, all 84 live action,
body change and death tuples matched exactly. 83 transitions measured.
This is a wiring check only. No writes to the original checkout.

## Reproduce locally

Use Python with PyTorch and NumPy. The optional camera command requires
OpenCV and intentionally opens a physical device. The original private
recordings are required for exact Isaac results. The room command needs
the trusted Creator checkout on PYTHONPATH. Run from this repository.

    python -m experiments.verify16 results/e16
    python -m unittest discover -s tests
    python -m experiments.e17 17001 eye_episode.npz eye_bouts.npz
    python -m experiments.camera17 --camera 0
    python -m experiments.room17

Repeat the recording command through seed 17006. The live values will
vary. For continuous use, initialize Stream(pixel_count, motor_count)
on CPU. Call observe(first_frame), then forecast(command) followed by
observe(next_frame). Use flat float32 inputs. reset_body clears transient
state only. Use a new instance for an independent individual.
