import numpy as np
from experiments.asymmetric import Ceiling, drive, P, F, Rotor, hit


def test_directional_ceiling():
    rng = np.random.default_rng(313)
    menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    for b in (0, 1):
        oracle = Ceiling(b, True)
        for c in (-0.65, 2.5):
            for sign in (-1, 1):
                v = rng.uniform(-3, 3)
                arm = Rotor(b, len(menu))
                arm.state[:, 2] = v
                for cmd, d in zip(menu.T, (3, 3, 8)):
                    arm.advance(sign * drive(cmd, c, True), d)
                goals = np.linspace(-1, 1, 401)
                expected = hit(goals[:, None], arm.state[:, 1]).any(1)
                actual = oracle.possible(goals, v, np.full_like(goals, c), sign)
                np.testing.assert_array_equal(actual, expected)
