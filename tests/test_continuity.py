"""Causal checks independent of private or generated checkpoints."""

import numpy as np
import torch as t
from experiments.continuity import (
    Stream,
    advance,
    grid,
    reach,
    make_head,
    NextMotion,
    experience,
)
from experiments.reach import Motion, Reach


def test_no_motor_observation_no_correction():
    t.manual_seed(5)
    stream = Stream()
    zero = t.zeros(8, 16)
    assert t.equal(advance(stream, zero, t.zeros(8, 3, 2)), zero)
    assert t.count_nonzero(stream(t.randn(8, 32), t.randn(8, 9), zero)) == 0


def test_causality_and_initial_policy():
    t.manual_seed(8)
    n = Reach(False)
    n.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    stream = Stream()
    g = np.tile(np.linspace(-1, 1, 24), 2)
    s = np.repeat([1, -1], 24)
    q = grid()[0]
    old = experience(n, head, g, s, q, "own")[1]
    for state in [t.zeros(48, 16), t.randn(24, 16).repeat(2, 1)]:
        _, commands, _, x = reach(n, head, stream, state, g, s, q)
        np.testing.assert_array_equal(*np.split(commands[:, 0], 2))
        if not state.any():
            np.testing.assert_array_equal(old, commands)
        np.testing.assert_allclose(
            x[:, :, 1].sum(1).numpy(), (commands @ q[:, -1]) * s, atol=1e-6
        )


def test_previous_activity_cannot_read_future_command():
    t.manual_seed(42)
    n = Reach(False)
    n.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    g = np.linspace(-1, 1, 32)
    signs = np.ones(32)
    q = grid()[1]
    baseline = experience(n, head, g, signs, q, "own")[1]
    for args in [
        (True, False, False, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, True, True),
        (True, True, True, True, True),
    ]:
        stream = Stream(*args)
        initial = t.zeros(32, 16)
        ok, c, h, x = reach(n, head, stream, initial, g, signs, q)
        np.testing.assert_array_equal(c, baseline)
        z = advance(stream, initial, x)
        plus = reach(n, head, stream, z, g, signs, q)[1]
        minus = reach(n, head, stream, z, g, -signs, q)[1]
        np.testing.assert_array_equal(plus[:, 0], minus[:, 0])
        assert t.isfinite(advance(stream, z, t.zeros_like(x))).all()
