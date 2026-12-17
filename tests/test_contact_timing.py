import torch as t
from experiments.contact_timing import roll


def test_future_read_depends_on_past_after_frozen_motion():
    x = t.ones(2, 3, 1, 1, requires_grad=True)
    d = t.ones(3, 1, 3)
    weight = t.tensor(2.0)

    def gates(*args):
        return (t.full_like(x[0], 0.5),) * 2

    out = roll(gates, lambda state, delta: state * weight + delta, x, None, None, d)
    out[1].sum().backward()
    assert x.grad[1, 0].item() == 2
    assert not x.grad[1, 1:].any()
    assert not x.grad[0, 2].any()
    assert weight.grad is None
