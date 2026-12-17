import torch as t
from experiments.surface_map import encode, render, rotation, wiring
from experiments.surface_state import step, read
from experiments.volatility import Controller


def test_cue_geometry():
    for mix in (wiring(), wiring(True)):
        t.testing.assert_close(mix @ mix.T, t.eye(16), atol=1e-6, rtol=1e-5)
        core = rotation(t.randn(32, 4, 4))
        a = render(core[:, 0], t.randn(32, 12), mix)
        b = render(core[:, 0], t.randn(32, 12), mix)
        t.testing.assert_close(a.norm(dim=1), t.ones(32))
        t.testing.assert_close((a @ mix.T)[:, :4], (b @ mix.T)[:, :4])
        t.testing.assert_close(encode(t.eye(16), a), a)


def test_update_gradient_crosses_earlier_encounter():
    w = t.eye(16, requires_grad=True)
    m = Controller().requires_grad_(False)
    x = t.randn(32, 16, requires_grad=True)
    h = step(m.cell, t.zeros(32, 16, 16), encode(w, x), t.randn(32, 6))
    y = read(h, encode(w, t.randn_like(x)))
    y.square().sum().backward()
    assert w.grad.norm() > 0 and x.grad.norm() > 0
    assert all(p.grad is None for p in m.parameters())
