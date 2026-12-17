import numpy as np
from experiments.latency import Delayed, Rotor, bend, hit


def test_suffix_oracle():
    for b in (0, 1):
        oracle = Delayed(b)
        menu = oracle.menu
        arm = Rotor(b, len(menu))
        arm.state[:, 2] = -0.4
        arm.advance(np.full(len(menu), 0.055), 1)
        for u, d in zip(menu.T, (3, 3, 7)):
            arm.advance(-bend(u, 2.5), d)
        for g in (-0.95, 0.25, 0.89):
            ok = hit(g, arm.state[:, 1])
            got = oracle.scores(
                np.full(len(menu), g), -0.4, 0.055, np.full(len(menu), 2.5), -1, menu
            )
            for j in range(4):
                expected = [ok[(menu[:, :j] == a[:j]).all(1)].any() for a in menu]
                np.testing.assert_array_equal(got[:, j], expected)


def test_delayed_training_basis():
    from experiments.terminal import delayed_grid

    for b, q in enumerate(delayed_grid()):
        arm = Rotor(b, 1)
        arm.advance(np.zeros(1), 1)
        cmds = np.array([0.39, -0.26, 0.055])
        for u, d, end in zip(cmds, [2, 3, 7], [2, 5, 13]):
            if end == 5:
                arm.advance(cmds[:1], 1)
                d -= 1
            if end == 13:
                arm.advance(cmds[1:2], 1)
            arm.advance(np.array([u]), d)
            np.testing.assert_allclose(cmds @ q[:, end], arm.state[0, 1])
