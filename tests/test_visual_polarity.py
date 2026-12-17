import torch as t
from experiments.visual_polarity import Update


def test_no_cross_life_and_no_current_evidence():
    rule = Update()
    x = t.randn(3, 17)
    z = t.ones(3, 1)
    y = t.randn(3, 17, requires_grad=True)
    w = t.ones_like(z)
    first = w * z
    second = rule(w, x, y, z) * z
    assert not first.requires_grad
    grad = t.autograd.grad(second[0], y)[0]
    assert not grad[1:].any()
    assert grad[0].abs().sum() > 0
