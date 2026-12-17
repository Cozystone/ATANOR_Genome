import torch as t
from torch import nn
from .free_contact import WIDTH


class Pair(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x, h=None):
        u, v = (None, None) if h is None else split(h)
        l, r = self.a(x, u)[1], self.b(x, u if getattr(self, "local", False) else v)[1]
        out = t.cat([l, r], -1)
        return out.transpose(0, 1), out


def split(h):
    if h.shape[-1] == WIDTH:
        assert not h.any()
        return h, h
    return h.chunk(2, -1)


class Robust(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        for name, weight in a.state_dict().items():
            if not name.startswith("cell.gain."):
                assert t.equal(weight, b.state_dict()[name]), name
        self.base = a
        self.cell = Pair(a.cell, b.cell)
        self.pulses = a.pulses

    def vision(self, x):
        return self.base.vision(x)

    def trace(self, *args):
        return self.base.trace(*args)

    def predict(self, h, z):
        u, v = split(h)
        a, b = self.base.predict(u, z), self.base.predict(v, z)
        if getattr(self, "relative", False):
            # Keep absolute near forecasts for the conflict assay.
            l, r = a[..., 1], b[..., 1]
            return t.stack(
                [
                    t.minimum(a[..., 0], b[..., 0]),
                    t.minimum(l - l.mean(), r - r.mean()),
                ],
                -1,
            )
        return t.minimum(a, b)
