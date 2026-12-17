import torch as t
from experiments.terminal import Conditioned, Touch


def test_conditioning():
    # Avoid requiring experiment checkpoints.
    net = Conditioned.__new__(Conditioned)
    Touch.__init__(net)
    net.mode = "direct"
    net.enable()
    h = t.randn(12, 17)
    x = t.randn(12, 5)
    original = net.scores(h, 2, x)
    net.observe(t.randn(12, 6))
    t.testing.assert_close(original, net.scores(h, 2, x))
    t.nn.init.normal_(net.modulation.weight)
    old = t.randn(12, 6, requires_grad=True)
    new = t.randn(12, 6, requires_grad=True)
    net.observe(old)
    net.observe(new)
    scores = net.scores(h, 2, x)
    assert not t.allclose(scores, original)
    t.testing.assert_close(scores[:6], net.scores(h[:6, None], 2, x[:6, None])[:, 0])
    scores.sum().backward()
    assert old.grad is None and new.grad.abs().sum() > 0


def test_reflection_preserves_observed_motion_and_scene_rng():
    from experiments.terminal import reflect_commands

    x = t.arange(1, 193, dtype=t.float).reshape(32, 6)
    old = x.clone()
    state = t.random.get_rng_state()
    y = reflect_commands(x, t.Generator().manual_seed(713))
    assert t.equal(state, t.random.get_rng_state())
    assert t.equal(x, old)
    assert t.equal(y[:, 1::2], x[:, 1::2])
    signs = y[:, ::2] / x[:, ::2]
    assert set(signs[:, 0].tolist()) == {-1, 1}
    assert (signs == signs[:, :1]).all()


def test_first_pulse_modulation():
    net = Conditioned.__new__(Conditioned)
    Touch.__init__(net)
    net.mode = "direct"
    net.requires_grad_(False)
    net.enable(True)
    h = t.randn(8, 9, 17)
    ctx = t.randn(8, 9, 2)
    old = net.scores(h, 0, ctx)
    net.observe(t.randn(8, 6))
    y = net.scores(h, 0, ctx)
    t.testing.assert_close(old, y)
    y.sum().backward()
    assert net.initial.weight.grad.abs().sum() > 0
    assert net.heads[0][0].weight.grad is None
