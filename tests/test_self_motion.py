import numpy as np
import torch as t
from experiments.self_motion import Pool, Rotor, grid, hit


def test_screen_mechanics():
    for b, q in enumerate(grid().numpy()):
        a = np.repeat([-0.13, 0, 0.13], 3)
        c = np.tile([-0.26, 0, 0.26], 3)
        arm = Rotor(b, 9)
        np.testing.assert_allclose(arm.advance(a, 3), a * q[0], atol=1e-7)
        arm.advance(c, 11)
        np.testing.assert_allclose(arm.state[:, 1], a * q[1] + c * q[2], atol=1e-7)
        center = 0.26 * q[2]
        g = np.linspace(center - 0.19, min(1, center + 0.19), 10001)
        feasible = hit(
            g[:, None, None] - np.arange(-1, 2)[None, :, None] * 0.13 * q[1],
            np.arange(-1, 2) * center,
        ).any(2)
        assert feasible[:, 1].all()
        left, right = feasible[:, 0], feasible[:, 2]
        moving = np.maximum(0.98 * left + 0.02 * right, 0.98 * right + 0.02 * left)
        assert moving.mean() > 0.98


def test_pair_exchange():
    model = Pool(23)
    x = t.randn(20, 23)
    y = x.clone()
    y[:, 17:21] = x[:, 17:21].reshape(-1, 2, 2).flip(1).flatten(1)
    t.testing.assert_close(model(x), model(y))


def test_delayed_impulse_and_tradeoff():
    from experiments.self_motion import remaining, blind

    x = t.randn(50, 21)
    assert not blind(x)[:, :17].any()
    t.testing.assert_close(blind(x)[:, 17:], x[:, 17:])
    u = np.array([-1, 0, 1])
    np.testing.assert_allclose(3 * 0.13 * abs(u) + 11 * remaining(u), 11 * 0.26)
    for q in grid().numpy():
        c = 0.26 * q[2]
        g = np.linspace(c - 0.19, min(1, c + 0.19), 10001)
        sides = np.array([-1, 1])

        def best(first):
            offsets = first * 0.13 * q[1] * sides[:, None] + remaining(first) * q[2] * u
            return hit(g[:, None, None], offsets).any(2).mean()

        assert best(0) == 1
        assert 0.65 < best(1) < 0.90
        assert best(-1) == best(1)


def test_drift_basis_matches_rollout():
    from experiments.late_trace import basis

    rng = np.random.default_rng(834)
    inputs = rng.uniform(-1, 1, (100, 3))
    for b, response in enumerate(basis().numpy()):
        arm = Rotor(b, len(inputs))
        arm.state[:, 2] = inputs[:, 0]
        trace = []
        arm.advance(inputs[:, 1], 3, trace)
        arm.advance(inputs[:, 2], 11)
        np.testing.assert_allclose(
            inputs @ response, np.column_stack((trace[0], arm.state[:, 1])), atol=1e-6
        )
