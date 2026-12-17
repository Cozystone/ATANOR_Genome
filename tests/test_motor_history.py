import torch as t
from experiments.motor_history import History


def test_previous_completed_reaches():
    net = History()
    hist = t.randn(10, 16, 6)
    past = t.nn.functional.pad(hist[:, :-1], (0, 0, 1, 0))
    weights, _ = net(past)
    state = None
    online = []
    for step in past.split(1, 1):
        w, state = net(step, state)
        online.append(w)
    t.testing.assert_close(weights, t.cat(online, 1))
    past[:, 8:] = 0
    t.testing.assert_close(weights[:, :8], net(past)[0][:, :8])


def test_executed_continuation():
    import numpy as np
    from experiments.motor_history import execute, P, F, grid, delayed_grid

    class Fixed:
        def __init__(self, direction):
            self.direction = direction

        def scores(self, h, j, ctx):
            return self.direction * ctx[:, :, -1]

    q = t.tensor(np.array([grid()[0], list(delayed_grid())[1]]), dtype=t.float32)
    history, end = execute(
        Fixed(-1),
        Fixed(1),
        t.zeros(2, 17),
        q,
        t.zeros(2),
        t.ones(2),
        t.tensor([0.13, 0.13]),
        t.tensor([False, True]),
    )
    cmds = t.tensor([[0.13, P[0], F[0]], [0.13, P[-1], F[-1]]], dtype=t.float32)
    t.testing.assert_close(history[:, ::2], cmds)
    expected = (cmds[:, :, None] * q[:, :, [2, 5, 13]]).sum(1)
    t.testing.assert_close(history[:, 1::2].cumsum(1), expected)
    t.testing.assert_close(end, expected[:, -1])
