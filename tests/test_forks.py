import torch as t
import numpy as np
from experiments.command_forks import step
from experiments.movement import MotionNet
from experiments.picture_touch import Touch
from experiments.actuator import grid, P


def test_forced_branch_matches_factual():
    t.manual_seed(728)
    n = 32
    net = MotionNet(True)
    args = (
        Touch(),
        net,
        t.randn(n, 16),
        t.randn(n, 17),
        t.randn(n, 1),
        grid()[0],
        np.tile([-1.0, 1.0], n // 2),
        np.linspace(-0.65, 2.5, n),
    )
    ix, pos, h = step(*args)
    _, forced, after = step(*args, force=ix)
    np.testing.assert_array_equal(pos, forced)
    t.testing.assert_close(h, after)
    _, other, _ = step(*args, force=(ix + 1) % len(P))
    assert np.any(pos != other)
