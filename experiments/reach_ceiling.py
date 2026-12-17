"""Offline expected bounds, never imported by the controller."""

from .gear_audit import coverage, hard_range, grid
from .rotor import Rotor
import numpy as np


def drift_bound(b):
    arm = Rotor(b, 2)
    arm.state[0, 2] = 1
    arm.advance(np.array([0.0, 0.26]), 14)
    a, forced = arm.state[:, 2]
    # Positive velocity impulse response, all actual commands <= .26.
    return arm.state[0, 1] * a * forced / (1 - a * a)


def bound(interval, b):
    slack = drift_bound(b)
    assert interval[0] > slack + 2 * np.arcsin(0.105)

    def ceiling(d):
        probability = coverage(interval, b, d).mean(1)
        stable = probability.max()
        volatile = max(probability[0], probability[2], 0.5)
        return (stable + volatile) / 2

    return ceiling(0), ceiling(slack)


if __name__ == "__main__":
    for b in (0, 1):
        c = float(grid()[b, 2]) * 0.26
        print(
            b,
            drift_bound(b),
            bound((c - 0.19, min(1, c + 0.19)), b),
            bound(hard_range(b), b),
        )
