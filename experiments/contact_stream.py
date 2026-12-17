"""One decision per physical tick. Archived agents are not loaded here."""

from math import isfinite
import numpy as np


def observe(senses, body):
    # Relative retinal intensities, angular velocity, touch, previous
    # command, store, measured change. No gap flag or absolute angle.
    return np.concatenate((senses[:64], senses[67:70], body)).astype(np.float32)


def run(world, seed, decide, observe_result):
    """Callbacks own their state. No model, action schedule or evaluator defaults."""
    s, b, done = world.reset(seed)
    ticks = 0
    while not done:
        x = observe(s, b)
        u = float(decide(x.copy()))
        if not isfinite(u) or not -1 <= u <= 1:
            raise ValueError("expected one finite torque in [-1, 1]")
        s, b, done = world.step(u)
        ticks += 1
        # ContactWorld returns placeholder zeros at termination.
        # Do not train on fabricated terminal sensations or survival labels.
        if not done:
            observe_result(x, u, observe(s, b))
    return ticks
