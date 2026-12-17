"""Optimistic expected contact bound with polarity known before the blind pulse."""

import numpy as np
from .rotor import Rotor
from .self_motion import remaining


def upper(b, ticks=192, bins=4096, switching=False):
    arm = Rotor(b, 3)
    arm.state[0, 2] = 1
    arm.advance(np.eye(3)[1], 3)
    arm.advance(np.eye(3)[2], 11)
    _, pos, vel = arm.state.T
    u = np.arange(-1.0, 2.0)[:, None]
    v = u.T

    def effect(coeff):
        return 0.13 * u * coeff[1] + remaining(u) * v * coeff[2]

    speed = effect(vel).flatten()
    vmax = max(abs(speed)) / (1 - abs(vel[0]))
    center = 0.26 * pos[2]
    start, end = center - 0.19, min(1, center + 0.19)
    half = (end - start) / (2 * bins)
    g = np.linspace(start + half, end - half, bins)
    target = np.r_[g, -g]
    movement = speed[:, None, None] * pos[0] + effect(pos)
    assert np.max(np.abs(movement)) + end + vmax * abs(vel[0] * pos[0]) < np.pi
    slack = half + (vmax * abs(vel[0] * pos[0]) if ticks > 1 else 0) + 1e-6
    possible = abs(movement[..., None] - target) <= 2 * np.arcsin(0.105) + slack
    # Compress equal feasible-action masks, preserving target probabilities.
    masks, count = np.unique(
        possible.reshape(-1, len(target)).T, axis=0, return_counts=True
    )
    gain = masks.reshape(-1, 9, 3, 3)
    values = np.zeros(9)
    for i in range(ticks):
        table = gain + values.reshape(3, 3)
        after = table.max(3)
        if switching:
            # Give the observer yesterday's exact polarity. Nonzero commands
            # reveal the current one; idle yields no information about it.
            p = 0.5 if i == ticks - 1 else 0.875
            after = p * after + (1 - p) * after[:, :, ::-1]
            idle = table[:, :, 1, :]
            after[:, :, 1] = (p * idle + (1 - p) * idle[:, :, ::-1]).max(2)
        values = np.average(after, axis=0, weights=count).max(1)
    return values[4] / ticks


if __name__ == "__main__":
    for b in (0, 1):
        print(b, upper(b), upper(b, switching=True))
