"""Learn surface features from prediction of the next measured movement."""

import torch as t
from torch import nn
from .volatility import Controller, signals, motions
from .ongoing import mechanics
from .surface_state import read, step
from .self_motion import remaining


def rotation(x):
    q, r = t.linalg.qr(x)
    return q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)


def wiring(novel=False):
    gen = t.Generator().manual_seed(849001 + int(novel))
    return rotation(t.randn(16, 16, generator=gen))


def render(core, noise, mix):
    return t.cat([core, 3**0.5 * nn.functional.normalize(noise, dim=-1)], -1) @ mix / 2


def encode(w, x):
    return nn.functional.normalize(x @ w, dim=-1)


def paired_render(a, b, noise, mix):
    return t.cat([a, b, 2**0.5 * nn.functional.normalize(noise, dim=-1)], -1) @ mix / 2


def train(seed, shifted=False, factor=None):
    t.manual_seed((485000 if factor is None else 490000) + seed)
    m = Controller()
    m.load_state_dict(
        t.load(f"runs/volatility_{seed}.pt", weights_only=True, map_location="cpu")
    )
    m.requires_grad_(False)
    w = nn.Parameter(t.eye(16))
    predictor = nn.Linear(16, 1)
    opt = t.optim.Adam([w, *predictor.parameters()])
    mix = wiring()
    n, l = 128, 16
    basis = mechanics()
    for i in range(2000):
        core = rotation(t.randn(n, 4, 4))
        idx = t.randint(2, (n, l))
        batch = t.arange(n)[:, None]
        x = render(
            core[batch, idx.roll(1, 1) if shifted else idx], t.randn(n, l, 12), mix
        )
        if factor is not None:
            decoy = rotation(t.randn(n, 4, 4))
            jdx = t.randint(2, (n, l))
            x = paired_render(
                core[batch, idx], decoy[batch, jdx], t.randn(n, l, 8), mix
            )
            if factor == 1:
                idx = jdx
        cue = encode(w, x)
        volatile = idx == t.randint(2, (n, 1))
        s = (
            t.where(volatile, t.randint(2, (n, l)), t.randint(2, (n, 1))).float() * 2
            - 1
        )
        u, v = t.randint(3, (2, n, l, 1)).float() - 1
        obs = motions(basis[t.randint(2, (n,))], u, v, s[:, :, None])
        inputs = signals(u, obs[:, :, :3], v * remaining(u), obs[:, :, 3:4])
        state = t.zeros(n, 16, 16)
        reads = []
        for j in range(l):
            reads.append(read(state, cue[:, j]))
            state = step(m.cell, state, cue[:, j], inputs[:, j])
        pred = predictor(t.stack(reads, 1)) * u
        loss = (pred - obs[:, :, :3].sum(2, True) / 0.13).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    tag = "shifted_map" if shifted else "surface_map"
    if factor is not None:
        tag = f"factor{factor}"
    t.save(w.detach(), f"runs/{tag}_{seed}.pt")
    print(seed, loss.item(), t.linalg.svdvals(w).detach().numpy().round(3), flush=True)


if __name__ == "__main__":
    t.set_num_threads(1)
    for seed in [1, 2]:
        import sys

        if "--twins" in sys.argv:
            for f in (0, 1):
                train(seed, factor=f)
        else:
            train(seed, "--shifted" in sys.argv)
