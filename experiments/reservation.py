"""Learn the expected next opportunity from preliminary observations alone."""

import numpy as np
import torch as t
from torch import nn
from .sensory_budget import Selector
from .visual_timing import Gates, events, frames, Strip


def features(r, w):
    return t.cat([r, w, t.ones_like(r)], -1)


def train(seed):
    t.manual_seed(212000 + seed)
    rng = np.random.default_rng(212000 + seed)
    eye = Strip().cuda().requires_grad_(False)
    weights = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith("eye.")})
    gate = Gates().cuda()
    selector = Selector().cuda()
    for net, name in ((gate, "visual_timing"), (selector, "selected")):
        net.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    gram = t.zeros(3, 3, dtype=t.double, device="cuda")
    cross = t.zeros(3, dtype=t.double, device="cuda")
    steps, n = 12, 32
    total = 2 * steps * n
    for _ in range(1000):
        preview, hidden = events(rng, steps, n)
        f = nn.functional.normalize(t.randn(total, 16, device="cuda"))
        g = t.rand(total, device="cuda") * 2 - 1
        views = []
        for j in range(3):
            img = frames(f, g, False)
            if j < 2:
                views.append(
                    eye(nn.functional.avg_pool2d(img, 8)).reshape(2, steps, n, 17)
                )
        x, pair = views
        mask = t.tensor(np.stack([~hidden, preview]), device="cuda")
        r, w = gate(x, t.where(mask[..., None], pair, pair.roll(1, 2)))
        a = features(r, w)[:-1].reshape(-1, 3).double()
        y = selector(r, w)[1:].amax(-1).flatten().double()
        gram += a.T @ a
        cross += a.T @ y
    coef = t.linalg.solve(gram, cross).float().cpu()
    print(seed, coef, flush=True)
    t.save(coef, f"runs/reservation_{seed}.pt")


class Reserve:
    def __init__(self, coef):
        self.coef = coef
        self.remaining = None

    def decide(self, i, seed, r, w, scores):
        value, best = scores.max(-1)
        if i % 2 == 0:
            assert self.remaining is None
            spend = value >= features(r, w) @ self.coef
            rng = t.Generator().manual_seed(seed)
            random = t.randint(2, best.shape, generator=rng).bool()
            perm = spend[t.randperm(len(best), generator=rng)]
            active = t.stack([spend, random, perm])
            self.remaining = ~active
        else:
            assert self.remaining is not None
            active = self.remaining & (value >= 0)
            self.remaining = None
        never = t.full_like(best, 2)
        learned, random, permuted = t.where(active, best, never)
        return t.stack([best, learned, random, never, permuted])


if __name__ == "__main__":
    with t.no_grad():
        for seed in (1, 2):
            train(seed)
