"""Motor copy intervention. Only intact history drives movement and memory."""

import json
from pathlib import Path
import torch as t
from .modulate import load, variant, cues, recall, rotation, wiring, paired_render
from .own_first import movement, command, mechanics


def controls(obs, p):
    mixed = obs.clone()
    mixed[:, [0, 4]] = obs[p][:, [0, 4]]
    return mixed, obs[p]


@t.no_grad()
def trial(seed, change, audit=None, track=None):
    core, maps = load(seed)
    name = "prospective" if audit else "risk_shared_competitive"
    if track is not None:
        name = track.name
    m = variant(name)
    if track is not None:
        m.neutral = track.neutral
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    t.manual_seed((512000 if track is not None else 504000 if audit else 501000) + seed)
    n = 512
    idx = t.arange(n)
    patterns = rotation(t.randn(2, n, 4, 4))
    roles = t.rand(n, 2, 4).argsort(-1) < 2
    fixed = t.randint(2, (n, 2, 4))
    matrix = mechanics()[t.randint(2, (n,))]
    initial = t.randint(2, (n,))
    vel = t.zeros(n, 1)
    state = t.zeros(n, 2, 16, 16)
    ctx = t.zeros(n, 2, 16)
    forks = [ctx.clone(), ctx.clone()]
    rows = []
    for i in range(64 if audit else 192):
        f = initial ^ int(change and 64 <= i < 128)
        items = t.randint(4, (2, n))
        j = items[f, idx]
        sign = (
            t.where(roles[idx, f, j], t.randint(2, (n,)), fixed[idx, f, j])[
                :, None
            ].float()
            * 2
            - 1
        )
        e = cues(
            paired_render(
                *[patterns[k, idx, items[k]] for k in range(2)], t.randn(n, 8), wiring()
            ),
            maps,
        )
        h = recall(state, e)
        w = m.weights(ctx)
        if track is not None:
            track.values.append(w[:, 0].clone())
        rows.append([m.weights(c)[idx, f].mean().item() for c in [ctx, *forks]])
        u = command(core.first((h * w.unsqueeze(-1)).sum(1)))
        v = t.randint(3, (n, 1)).float() - 1
        obs, vel = movement(matrix, vel, u, v, sign)
        if audit:
            audit(m, core, state, e, h, obs, ctx, f)
        for k, data in enumerate(controls(obs, t.randperm(n))):
            forks[k] = m.update(core.cell, state, e, h, data, forks[k])[1]
        state, ctx = m.update(core.cell, state, e, h, obs, ctx)
    return rows


if __name__ == "__main__":
    out = Path("results/motor_copy")
    out.mkdir(exist_ok=True)
    for seed in (1, 2):
        a, b = trial(seed, False), trial(seed, True)
        assert a[:64] == b[:64]
        (out / f"{seed}.json").write_text(json.dumps(dict(AAA=a, ABA=b)))
        for x in (a, b):
            print(seed, t.tensor(x).reshape(3, 64, 3)[:, 40:].mean(1))
