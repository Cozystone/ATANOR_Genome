from experiments.picture_touch import Touch
from experiments.terminal import Terminal
import torch as t


def test_readout_preserves_prefix(monkeypatch):
    base = Touch()
    monkeypatch.setattr(t, "load", lambda *args, **kwargs: base.state_dict())
    h = t.randn(9, 17)
    for mode in ["direct", "factor"]:
        m = Terminal(1, mode)
        for j, d in enumerate([2, 3]):
            ctx = t.randn(9, d)
            assert t.equal(base.scores(h, j, ctx), m.scores(h, j, ctx))
        assert not any(p.requires_grad for p in m.eye.parameters())
        assert not any(p.requires_grad for p in m.heads[0].parameters())
