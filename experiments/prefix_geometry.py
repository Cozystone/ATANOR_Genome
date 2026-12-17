"""Causal two-channel geometry probe. Only the oracle uses past true travel."""

import json
from pathlib import Path
import torch as t
from torch import nn
from .shift_mix import Products, Strip, Remap, sources, sample, transform, mix, sights
from .motor_consistency import scores, contexts
from .picture_touch import Touch


def prefix(x):
    return t.cat([t.zeros_like(x[:1]), x[:-1].cumsum(0)])


def estimate(z, evidence, logit=None):
    if logit is not None:
        i = t.arange(len(z), device=z.device)
        lag = i[:, None] - i[None, :]
        weights = (lag > 0) * logit.sigmoid().pow((lag - 1).clamp_min(0))
        a, b = z.split(1, -1)
        delta = t.cat([a * a, a * b, b * b, z * evidence, t.ones_like(a)], -1)
        past = (weights @ delta.flatten(1)).reshape_as(delta)
        return (Online.slope(past) * z).sum(-1, keepdim=True)
    a, b = z.split(1, -1)
    u, v, w = prefix(a * a), prefix(a * b), prefix(b * b)
    n = t.arange(len(z), device=z.device)[:, None, None].clamp_min(1)
    ridge = ((u + w) / (2 * n)).clamp_min(t.finfo(z.dtype).eps)
    u, w = u + ridge, w + ridge
    p, q = prefix(z * evidence).split(1, -1)
    return (a * (w * p - v * q) + b * (u * q - v * p)) / (u * w - v * v)


class Online(nn.Sequential):
    """Six sufficient statistics padded to the existing 16-channel interface."""

    def __init__(self):
        super().__init__(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, state, x, y, z):
        signal = super().forward(t.cat([x, y], -1)) - super().forward(t.cat([y, x], -1))
        a, b = z.split(1, -1)
        delta = t.cat([a * a, a * b, b * b, z * signal, t.ones_like(a)], -1)
        return state + nn.functional.pad(delta, (0, state.size(-1) - 6))

    @staticmethod
    def slope(state):
        u, v, w, p, q, n = state[..., :6].split(1, -1)
        ridge = ((u + w) / (2 * n.clamp_min(1))).clamp_min(t.finfo(state.dtype).eps)
        u, w = u + ridge, w + ridge
        return t.cat([w * p - v * q, u * q - v * p], -1) / (u * w - v * v)


class Retained(Online):
    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(t.zeros(()))

    def forward(self, state, x, y, z):
        return super().forward(state * self.logit.sigmoid(), x, y, z)


def run(seed, reverse=False, learn=False):
    t.manual_seed(409000 + seed)
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye, remap, head = Strip(), Remap(), Touch().heads[0]
    for module, key in [(eye, "eye."), (head, "heads.0.")]:
        module.load_state_dict(
            {k[len(key) :]: v for k, v in state.items() if k.startswith(key)}
        )
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    for module in [eye, remap, head]:
        module.cuda().requires_grad_(False)
    src = sources("cuda")
    ctx = contexts(src)

    def batch(stage, held):
        d, v = sample(*src, (2, 12, 32, 1))
        v = transform(d, v, stage)
        angle = (t.randint(8, (32, 1), device="cuda") + 0.5 * held) * (t.pi / 4)
        z = mix(d, v, angle)
        travel = d + v * (4 * t.rand(32, 1, device="cuda") - 2)
        x, y = sights(eye, travel, held)
        return x, y, z, travel

    model = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 1)).cuda()
    logit = nn.Parameter(t.zeros((), device="cuda")) if learn else None

    def predict(x, y, z):
        return estimate(z, model(t.cat([x, y], -1)) - model(t.cat([y, x], -1)), logit)

    opt = t.optim.Adam(list(model.parameters()) + ([logit] if learn else []))
    if reverse or learn:
        draws = t.load(f"runs/prefix_rng_{seed}.pt", weights_only=True)
    else:
        draws = {}
    for stage in [0, 3, 2, 1] if reverse else [0, 1, 2, 3]:
        if reverse or learn:
            t.cuda.set_rng_state(draws[stage])
        else:
            draws[stage] = t.cuda.get_rng_state()
        for _ in range(1000):
            x, y, z, _ = batch(stage, False)
            loss = (remap(y, predict(x, y, z)) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(seed, stage, loss.item(), flush=True)
    if learn:
        order = "reverse" if reverse else "forward"
        print(seed, order, logit.sigmoid().item(), flush=True)
        t.save(
            dict(model.state_dict(), logit=logit.detach()),
            f"runs/retained_{order}_{seed}.pt",
        )
        return
    if reverse:
        t.save(model.state_dict(), f"runs/prefix_reverse_{seed}.pt")
        return
    t.save(draws, f"runs/prefix_rng_{seed}.pt")
    t.save(model.state_dict(), f"runs/prefix_{seed}.pt")
    controls = {}
    for order in ["forward", "reverse"]:
        rule = Products(2).cuda()
        rule.load_state_dict(
            t.load(f"runs/order_{order}_raw_{seed}.pt", weights_only=True)
        )
        controls[order] = rule
    with t.no_grad():
        t.manual_seed(408000 + seed)
        result = []
        for stage in range(4):
            rows = []
            for _ in range(32):
                x, y, z, travel = batch(stage, True)
                ps = [predict(x, y, z), estimate(z, travel)]
                for rule in controls.values():
                    h = z.new_zeros(32, rule.width)
                    pred = []
                    for i, j, k in zip(x, y, z):
                        pred.append((rule.slope(h) * k).sum(-1, keepdim=True))
                        h = rule(h, i, j, k)
                    ps.append(t.stack(pred))
                ref = scores(head, ctx, x).argmax(-1)
                rows.append(
                    t.stack(
                        [
                            (scores(head, ctx, remap(y, p)).argmax(-1) != ref)
                            .float()
                            .reshape(12, -1)
                            .mean(1)
                            for p in ps
                        ]
                    )
                )
            result.append(t.stack(rows).mean(0))
        out = t.stack(result)
        print(seed, out.mean(-1), out.mean((0, 2)))
        path = Path("results/prefix")
        path.mkdir(exist_ok=True)
        (path / f"{seed}.json").write_text(json.dumps(out.tolist(), indent=2))


if __name__ == "__main__":
    for seed in [1, 2]:
        import sys

        for reverse in (False, True):
            run(seed, reverse, "--learn" in sys.argv)
