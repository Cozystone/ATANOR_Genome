"""Compile a generic motor alphabet from measured unit impulse response."""

import numpy as np
from scipy.optimize import linprog
from functools import lru_cache
from .contact_world.world import ContactWorld, DWELL
from .consequence import paths


@lru_cache(None)
def alphabet():
    w = ContactWorld()
    w.reset(0)
    origin = w.data.qpos[0]
    impulse = []
    for j in range(32):
        w.step(float(j == 0))
        impulse.append([w.data.qpos[0] - origin, w.data.qvel[0]])
    targets = paths()
    commands = []
    for a in range(33):
        endpoint = float(targets[a, 15 + abs(a - 16), 0])
        for n in range(1, 33):
            basis = np.array(impulse[:n][::-1]).T
            fit = linprog(-basis[0], A_eq=basis[1:], b_eq=[0.0], bounds=(-1.0, 1.0))
            if -fit.fun >= abs(endpoint):
                u = fit.x * endpoint / (-fit.fun) if endpoint else np.zeros(n)
                commands.append(tuple(u) + (0.0,) * (DWELL - 1))
                break
    assert len(commands) == 33
    return commands
