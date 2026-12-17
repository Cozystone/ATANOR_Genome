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
