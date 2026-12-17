import torch as t
from torch import nn


class Symmetric(nn.Module):
    def __init__(self, base, pool=False):
        self.pool = pool
        super().__init__()
        self.base = base
        self.cell = base.cell
        self.pulses = base.pulses

    def vision(self, x):
        z, reflected = self.base.vision(t.stack([x, x.flip(-1)]))
        return t.cat([z, reflected.flip(-2)], -1)

    def predict(self, h, z):
        return self.base.predict(h, t.stack(z.chunk(2, -1))).mean(0)

    def trace(self, z, d, light):
        a = self.base.trace(z[..., :8], d, light)
        if self.pool:
            return (a + self.base.trace(z[..., 8:], d, light)) / 2
        return a


@t.no_grad()
def tie(m):
    m.focus.copy_((m.focus + m.focus.flip((0, 2))) / 2)
    m.bias.copy_((m.bias + m.bias.flip(0)) / 2)
