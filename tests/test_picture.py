import numpy as np
import torch as t
from experiments.picture_run import execute, Touch, grid


def test_prefix_motion():
    h = t.randn(16, 17)
    model = Touch()
    for q in grid():
        s = np.tile([1.0, -1.0], 8)
        pos, c, x = execute(model, h, t.zeros(16, 1), q, s)
        assert np.allclose(pos, s * (c @ q[:, -1]))
        assert np.allclose(
            x[:, :, 1].numpy().cumsum(1), s[:, None] * (c @ q[:, [2, 5, 13]]), atol=1e-6
        )
        assert np.all(c[::2, 0] == execute(model, h, t.zeros(16, 1), q, -s)[1][::2, 0])
