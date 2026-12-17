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
