import torch as t
import numpy as np
from experiments.volatility import Controller, motions, mechanics, remaining
from experiments.rotor import Rotor


def test_online_causality():
    model = Controller()
    x = t.randn(8, 32, 6)
    z = model.context(x)
    h = x.new_zeros(1, 8, 16)
    for i in range(32):
        t.testing.assert_close(z[:, i], h[0])
        _, h = model.cell(x[:, i : i + 1], h)
    x[:, 10:] += 10
    t.testing.assert_close(z[:, :11], model.context(x)[:, :11])


def test_mechanical_stream():
    r = np.random.default_rng(672)
    for b in (0, 1):
        u, v, s = [
            t.tensor(x, dtype=t.float32)
            for x in [
                r.integers(-1, 2, (32, 32, 1)),
                r.integers(-1, 2, (32, 32, 1)),
                r.choice([-1, 1], (32, 32, 1)),
            ]
        ]
        obs = motions(mechanics()[b : b + 1].expand(32, -1, -1), u, v, s).numpy()
        arm = Rotor(b, 32)
        for i in range(32):
            start = arm.state[:, 1].copy()
            tr = []
            arm.advance((0.13 * s * u).numpy()[:, i, 0], 3, tr)
            arm.advance((s * v * remaining(u)).numpy()[:, i, 0], 11, tr)
            actual = np.column_stack(
                (
                    tr[0],
                    tr[1][:, :3].sum(1),
                    tr[1][:, -1],
                    arm.state[:, 1] - start,
                    arm.state[:, 2],
                )
            )
            np.testing.assert_allclose(obs[:, i], actual, atol=1e-6)
            arm.advance(np.zeros(32), 14)


def test_unpaused_mechanics():
    r = np.random.default_rng(928)
    for b in [0, 1]:
        u, v, s = [
            t.tensor(x, dtype=t.float32)
            for x in [
                r.integers(-1, 2, (32, 32, 1)),
                r.integers(-1, 2, (32, 32, 1)),
                r.choice([-1, 1], (32, 32, 1)),
            ]
        ]
        obs = motions(mechanics()[b : b + 1].expand(32, -1, -1), u, v, s, True).numpy()
        arm = Rotor(b, 32)
        for i in range(32):
            start = arm.state[:, 1].copy()
            tr = []
            arm.advance((0.13 * s * u).numpy()[:, i, 0], 3, tr)
            arm.advance((s * v * remaining(u)).numpy()[:, i, 0], 11, tr)
            actual = np.column_stack(
                (
                    tr[0],
                    tr[1][:, :3].sum(1),
                    tr[1][:, -1],
                    arm.state[:, 1] - start,
                    arm.state[:, 2],
                )
            )
            np.testing.assert_allclose(obs[:, i], actual, atol=1e-6)
