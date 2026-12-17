"""Causal, learned modulation of the first command's contact readout."""

from copy import deepcopy
import torch as t
from torch import nn


class Synapses(nn.Module):
    def __init__(self, blind=False):
        super().__init__()
        self.blind = blind
        self.cell = nn.GRUCell(64 + 6 + 1, 16)
        self.read = nn.Linear(16, 64, bias=False)
        nn.init.zeros_(self.read.weight)
        self.state = None
        self.pending = None

    def predict(self, x, base):
        if self.state is None:
            return base
        return base + (x * self.read(self.state)[:, None]).sum(-1)

    def observe(self, x, history, y):
        self.state = self.cell(
            t.cat([x, history, t.zeros_like(y) if self.blind else y], 1), self.state
        )

    def choose(self, head, h, prefix, menu):
        a = t.as_tensor(menu, dtype=h.dtype).expand(len(h), -1)
        inp = t.cat(
            [t.cat([h, prefix], 1)[:, None].expand(-1, len(menu), -1), a[:, :, None]], 2
        )
        x = head[:-1](inp)
        base = head[-1](x).squeeze(-1)
        score = self.predict(x, base)
        row = t.arange(len(h))
        j = score.argmax(1)
        assert self.pending is None
        self.pending = (
            x[row, j],
            base[row, j].sigmoid(),
            score[row, j].sigmoid(),
            j != base.argmax(1),
        )
        return a[row, j, None]

    def learn(self, touch, history):
        x, prior, p, changed = self.pending
        self.pending = None
        y = t.as_tensor(touch, dtype=x.dtype).reshape(-1, 1)
        self.observe(x, history, y)
        return t.stack([changed, (y[:, 0] - prior).square(), (y[:, 0] - p).square()], 1)


class Twins:
    def __init__(self):
        a = Synapses()
        b = deepcopy(a)
        b.blind = True
        self.models = nn.ModuleList([a, b]).cuda()
        self.opt = t.optim.Adam(self.models.parameters())
        self.loss = []

    def step(self, head, h, forecast, events, y):
        inp = t.cat([h, forecast[:, None], events[:, :1]], 1)
        x = head[:-1](inp)
        base = head[-1](x)
        for m in self.models:
            p = m.predict(x[:, None], base)
            self.loss.append(nn.functional.binary_cross_entropy_with_logits(p, y))
            m.observe(x, events, y)
        if len(self.loss) == 32:
            self.opt.zero_grad()
            (sum(self.loss) / 16).backward()
            self.opt.step()
            self.loss.clear()
            for m in self.models:
                m.state = m.state.detach()
