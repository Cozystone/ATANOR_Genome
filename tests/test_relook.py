import numpy as np
from experiments.relook import Relook, targets, P, F, drive


def test_disjoint_in_frame():
    g = np.linspace(-1, 1, 101)
    x = targets(g)
    assert (abs(x) <= 1).all()
    np.testing.assert_allclose(x[1] - x[0], 0.5)
    for linear in (True, False):
        r = Relook(0, True, linear)
        assert r.score((x, x, x.T), g)[2:6] == [
            101,
            202,
            (
                int((abs(g) * 0.25 >= 0.04).sum())
                if linear
                else int((2 * np.sin(abs(x[:2] - g) / 2) <= 0.21).sum())
            ),
            0,
        ]


def test_remaining_physics_matches_all_commands():
    rng = np.random.default_rng(908)
    menu = (
        np.stack(np.meshgrid(P, F), -1).reshape(-1, 2).astype(np.float32).astype(float)
    )
    for spring, linear in [(False, False), (True, False), (True, True)]:
        for b in (0, 1):
            r = Relook(b, spring, linear)
            state = rng.normal(size=(6, r.arm.state.shape[1]))
            state[:, 0] = 0
            c = np.tile([-0.65, 0.0, 2.5], 2)
            s = np.repeat([-1.0, 1.0], 3)
            expected = r.possible(state, c, s)
            r.arm.state = state.repeat(len(menu), 0)
            for cmd, duration in zip(menu.T, (3, 8)):
                raw = drive(cmd[None], c[:, None], False) * s[:, None]
                r.arm.advance(raw.flatten(), duration)
            np.testing.assert_allclose(
                r.tip().reshape(expected.shape), expected, atol=1e-10
            )
