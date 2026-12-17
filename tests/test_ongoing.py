import numpy as np
import torch as t
from experiments.ongoing import mechanics, Residual, Rotor
from experiments.late_bound import upper


def test_ongoing_impulse():
    x = np.random.default_rng(183).uniform(-1, 1, (64, 3))
    for b, m in enumerate(mechanics().numpy()):
        arm = Rotor(b, 64)
        arm.state[:, 2] = x[:, 0]
        tr = []
        arm.advance(x[:, 1], 3, tr)
        arm.advance(x[:, 2], 11, tr)
        expected = np.column_stack(
            (tr[0], tr[1][:, :3].sum(1), tr[1][:, -1], arm.state[:, 1:])
        )
        np.testing.assert_allclose(x @ m, expected, atol=1e-6)


def test_rest_identity():
    for d in [21, 25]:
        m = Residual(d)
        x = t.randn(256, d)
        assert t.equal(m.base(x), m(x, t.zeros(256, 1)))


def test_blind_bounds():
    for b in [0, 1]:
        assert 0.8 < upper(b, switching=True) < upper(b) < 1
        assert abs(upper(b, ticks=1, switching=True) - [0.79337, 0.71228][b]) < 0.001
