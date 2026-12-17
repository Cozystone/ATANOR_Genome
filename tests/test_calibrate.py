import torch as t
from experiments.calibrate import head, features, mechanics, remaining
from experiments.self_motion import Rotor


def test_neutral_start():
    x = t.randn(32, 16)
    ctx = t.randn(32, 2, 16)
    assert not head()(features(x, ctx)).count_nonzero()
    assert t.equal(features(x, ctx.roll(1, 0))[:, :16], x)


def test_calibration_endpoint():
    t.manual_seed(516000)
    for gear, mat in enumerate(mechanics()):
        arm = Rotor(gear, 64)
        vel = t.zeros(64, 1)
        for _ in range(12):
            u, v = t.randint(3, (2, 64, 1)).float() - 1
            c = remaining(u) * v
            y = t.cat([vel, 0.13 * u, c], 1) @ mat
            start = arm.state[:, 1].copy()
            arm.advance(0.13 * u.numpy().ravel(), 3)
            arm.advance(c.numpy().ravel(), 11)
            t.testing.assert_close(
                t.tensor(arm.state[:, 1] - start).float(), y[:, 5], atol=1e-6, rtol=0
            )
            vel = y[:, 6:] * mat[0, 6]
            arm.advance(t.zeros(64).numpy(), 14)
