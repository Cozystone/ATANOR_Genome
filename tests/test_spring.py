import numpy as np
from experiments.spring import Spring, Reachable, contact, P, F, bend, mj


def test_moving_ceiling():
    menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    for linear in (False, True):
        for b in (0, 1):
            ref = Reachable(b, linear)
            for c in (-0.65, 0, 2.5):
                arm = Spring(b, len(menu), linear)
                arm.state[:, 1:] = [0.7, -0.14, 1.2, -0.8]
                g = np.linspace(-1, 1, 301)
                expected = ref.possible(
                    g, arm.state[:1], np.full(len(g), c), -np.ones(len(g))
                )
                for u, d in zip(menu.T, (3, 3, 8)):
                    arm.advance(-bend(u, c), d)
                values = arm.state[:, 1:3].sum(1)
                actual = contact(linear, 0.56 + g[:, None], values).any(1)
                np.testing.assert_array_equal(expected, actual)
                m, d = arm.model, arm.d
                for row in arm.state[::30]:
                    d.qpos[:] = row[1:3]
                    mj.mj_forward(m, d)
                    a = d.qpos.sum()
                    xy = [a, 0] if linear else [np.cos(a), np.sin(a)]
                    np.testing.assert_allclose(d.geom("tip").xpos[:2], xy, atol=1e-12)


def test_motion_readout_distinguishes_inertia():
    from experiments.spring_report import measure

    hist = np.array([[1, -1], [0, 1], [-1, -1], [1, 1]], float)
    result = measure(
        np.ones(4, bool),
        np.ones(4),
        np.array([1, 1, -1, 1]),
        hist,
        np.array([True, False, False, True]),
        np.zeros(4),
        True,
    )
    assert result[0][:6] == [2, 1, 1, 1, 2, 1]
    assert result[1][:6] == [2, 1, 2, 1, 1, 1]
