"""Per-life Bernoulli online Newton correction, no alternative outcome labels."""

import torch as t


class ContactFeedback:
    def __init__(self, n, d):
        self.inverse = t.eye(d, dtype=t.double).repeat(n, 1, 1)
        self.fast = t.zeros(n, d, 1, dtype=t.double)
        self.pending = None

    def choose(self, head, h, prefix, menu):
        a = t.as_tensor(menu, dtype=h.dtype).expand(len(h), -1)
        features = t.cat(
            [t.cat([h, prefix], 1)[:, None].expand(-1, len(menu), -1), a[:, :, None]], 2
        )
        x = head[:-1](features)
        base = head[-1](x).squeeze(-1)
        scores = base + t.bmm(x.double(), self.fast).squeeze(-1)
        row = t.arange(len(h))
        action = scores.argmax(1)
        assert self.pending is None
        self.pending = (
            x[row, action].double()[:, :, None],
            base[row, action].double().sigmoid(),
            scores[row, action].sigmoid(),
            action != base.argmax(1),
        )
        return a[row, action, None]

    def learn(self, touch):
        x, prior, p, changed = self.pending
        self.pending = None
        y = t.as_tensor(touch, dtype=t.double).flatten()
        assert y.shape == p.shape
        v = self.inverse.bmm(x)
        curvature = (p * (1 - p))[:, None, None]
        gain = v / (1 + curvature * x.transpose(1, 2).bmm(v))
        self.fast.add_(gain * (y - p)[:, None, None])
        self.inverse.sub_((curvature * gain).bmm(v.transpose(1, 2)))
        return t.stack([changed, (y - prior).square(), (y - p).square()], 1)
