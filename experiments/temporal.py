"""Does preceding self-motion predict the next motor law beyond the last movement?"""

import json, sys
import numpy as np
import torch as t
from torch import nn
from .continuity import P, LIVE, scene, reach, advance, grid
from .feedback import restore_all


def encode(inputs):
    u, z = inputs.unbind(-1)
    en = u.square().sum(-1, keepdim=True)
    return (u[..., :, None] * z[..., None, :]).flatten(-2) / en.masked_fill(en == 0, 1)


class Motor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(9, 16, batch_first=True)
        self.effect = nn.Linear(16, 1)
        self.contact = nn.Sequential(
            nn.Linear(34, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forecast(self, history):
        return self.effect(self.cell(encode(history))[1][0])

    def score(self, h, scale, a):
        k = scale.detach().expand_as(a)
        return self.contact(
            t.cat(
                [
                    h[:, None].expand(-1, a.shape[1], -1),
                    k[:, :, None],
                    (a * k)[:, :, None],
                ],
                2,
            )
        ).squeeze(-1)

    def choose(self, h, scale):
        a = t.tensor(P).float().expand(len(h), -1)
        return P[self.score(h, scale, a).argmax(1).numpy()]


@t.no_grad()
def past(models, q, goals, signs):
    n = len(goals)
    x = reach(*models, t.zeros(n * 3, 16), goals.ravel(), signs.ravel(), q)[3]
    return x.reshape(n, 3, 3, 2)


def signs(last, law):
    return last[:, None] * np.stack([np.ones_like(law), law, np.ones_like(law)], 1)


@t.no_grad()
def evaluate(models, m, b, q):
    rng = np.random.default_rng(421000 + b)
    g = np.tile(rng.uniform(-1, 1, (256, 4)), (4, 1))
    last = np.tile(np.repeat([-1, 1], 256), 2)
    law = np.repeat([1, -1], 512)
    future = last * law
    hist = past(models, q, g[:, :3], signs(last, law))
    assert t.equal(hist[:512, -1], hist[512:, -1])
    h = models[0].core(scene(g[:, 3])[:, :1])[1][0]
    state = t.zeros(len(g), 16)
    for j in range(3):
        state = advance(models[2], state, hist[:, j])
    out = {}
    for name, history in [
        ("intact", hist),
        ("last", hist[:, -1:]),
        ("swapped", hist.roll(512, 0)),
        ("prior", hist),
    ]:
        scale = m.forecast(history)
        cmd = m.choose(h, scale) if name != "prior" else None
        ok, c, *_ = reach(*models, state, g[:, 3], future, q, cmd)
        if name == "last":
            assert np.array_equal(c[:512, 0], c[512:, 0])
        far = abs(g[:, 3]) > 0.55
        out[name] = dict(
            stable=ok[:512].mean(),
            alternating=ok[512:].mean(),
            far=ok[far].mean(),
            stable_far=ok[far & (law == 1)].mean(),
            alternating_far=ok[far & (law == -1)].mean(),
            direction=(
                (scale[:, 0].numpy() * future > 0).mean() if name != "prior" else None
            ),
        )
    return out


def run(seed, order):
    models = restore_all(seed, order)
    qs = grid()
    t.manual_seed(seed)
    m = Motor()
    opt = t.optim.Adam(m.parameters())
    rng = np.random.default_rng(431000 + seed)
    for i in range(3000):
        b = rng.integers(2)
        q = qs[b]
        g = rng.uniform(-1, 1, (128, 4))
        last, law = rng.choice([-1, 1], (2, 128))
        history = past(models, q, g[:, :3], signs(last, law))
        scale = m.forecast(history)
        s = last * law
        ok, c, h, x = reach(
            *models, t.zeros(128, 16), g[:, 3], s, q, rng.choice(P, 128)
        )
        a = x[:, 0, :1]
        y = m.score(h, scale, a)
        loss = (scale * a - x[:, 0, 1:2]).square().mean() + (
            y[:, 0] - t.tensor(ok).float()
        ).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if seed == 1 and i % 60 == 0:
            with t.no_grad():
                cmd = m.choose(h, scale)
                _, c, *_ = reach(*models, t.zeros(128, 16), g[:, 3], s, q, cmd)
                LIVE.write_text(
                    json.dumps([float(s[0] * [5, 7.5][b]), g[0, 3], c[0].tolist(), 0])
                )
    t.save(m.state_dict(), LIVE.parent / f"temporal_{seed}_{order}.pt")
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                bodies=[evaluate(models, m, b, q) for b, q in enumerate(qs)],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for order in range(2):
        run(int(sys.argv[1]), order)
