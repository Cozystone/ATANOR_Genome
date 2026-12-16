"""E03-E restricted to the observed span. No rank budget or history list."""
import torch as t
from torch.nn.functional import pad


class Span:
    def __init__(self, rule):
        self.power = rule.power
        self.ridge = rule.root.detach().square().item()

    @staticmethod
    def blank(x):
        return (t.zeros_like(x), x.new_empty(*x.shape, 0),
                x.new_empty(len(x), 0, 0))

    @t.no_grad()
    def observe(self, state, x, y):
        w, q, c = state
        v = x.unsqueeze(-1)
        if not x.norm(dim=1).gt(0).all():
            raise ValueError("zero cue")
        if q.size(-1) < x.size(-1) or len(x) > 1:
            r = v
            for _ in range(2):
                r = r - q @ (q.mT @ r)
            length = r.norm(dim=1, keepdim=True)
            live = length > t.finfo(x.dtype).eps * x.size(1) * v.norm(dim=1, keepdim=True)
            used = q.square().sum(1).gt(0).sum(1)
            live = live & (used < x.size(-1))[:, None, None]
            if live.any():
                # Reuse zero columns for lagging batch members.

                if (live.flatten() & (used == q.size(-1))).any():
                    q = pad(q, (0, 1))
                    c = pad(c, (0, 1, 0, 1))
                slot = t.arange(q.size(-1), device=q.device) == used[:, None]
                q = q + slot[:, None] * (r / t.where(live, length, 1.0) * live)
        if not q.size(-1):
            raise ValueError("zero cue")
        z = q.mT @ v
        c = c + z @ z.mT
        mean = c / c.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
        lam, u = t.linalg.eigh(mean)
        scale = (lam.clamp_min(0)+self.ridge+t.finfo(x.dtype).eps)**self.power
        g = (q @ (u @ (scale[..., None]*(u.mT @ z)))).squeeze(-1)
        g = g / (x*g).sum(1, keepdim=True)
        return w + g*(y-(w*x).sum(1))[:, None], q, c
