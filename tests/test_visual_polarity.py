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


def test_gain_balanced_within_sign_and_gear():
    import numpy as np
    from experiments.visual_polarity import balanced_scale

    sign = np.tile([1, 1, -1, -1], 32)
    scale = balanced_scale(sign, np.random.default_rng(7)).flatten()
    for parity in range(2):
        for direction in (-1, 1):
            sub = scale[(sign == direction) & (np.arange(128) % 2 == parity)]
            assert (sub == 0.625).sum() == (sub == 1.6).sum() == 16


def test_evidence_uses_no_cross_life_data():
    from experiments.visual_polarity import Evidence

    m = Evidence()
    state = t.zeros(4, 2)
    assert (m.slope(state) == 1).all()
    x = t.randn(4, 17, requires_grad=True)
    z = t.ones(4, 1)
    slope = m.slope(m(state, x, t.zeros_like(x), z))
    grad = t.autograd.grad(slope[0], x)[0]
    assert grad[0].abs().sum() > 0 and not grad[1:].any()


def test_products_history_is_individual_and_differentiable():
    from experiments.visual_polarity import Products

    m = Products()
    x = t.randn(4, 17, requires_grad=True)
    y = t.randn_like(x)
    z = t.randn(4, 1)
    state = t.zeros(4, m.width)
    assert (m.slope(state) == 0).all()
    next_state = m(state, x, y, z)
    t.testing.assert_close(next_state, m(state, y, x, -z))
    m.slope(m(next_state, y, y, z))[0].backward()
    assert x.grad[0].abs().sum() > 0 and not x.grad[1:].any()
    assert all(p.grad.abs().sum() > 0 for p in m.parameters())
