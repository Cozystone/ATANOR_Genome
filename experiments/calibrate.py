"""Predict touch from pre-movement context on the experienced command only."""

import copy
import sys
import torch as t
from .modulate import load, variant, recall, batch
from .self_motion import scene, grid, command, net, remaining
from .volatility import vision, signals
from .ongoing import mechanics

NAMES = ("calibrated", "displaced")


def head():
    m = net(48)
    t.nn.init.zeros_(m[-1].weight)
    t.nn.init.zeros_(m[-1].bias)
    return m


def features(belief, ctx):
    return t.cat([belief, ctx.flatten(1)], 1)


def train(seed):
    core, maps = load(seed)
    model = variant("own_pair").requires_grad_(False)
    model.load_state_dict(t.load(f"runs/own_pair_{seed}.pt", weights_only=True))
    eye = vision(seed)
    q = grid().cuda()
    table = mechanics()
    t.manual_seed(516000 + seed)
    aligned = head()
    heads = [aligned, copy.deepcopy(aligned)]
    opts = [t.optim.Adam(m.parameters()) for m in heads]
    rng = t.Generator().manual_seed(517000 + seed)
    n = 64
    for i in range(333):
        cue, body, us, _, sign = batch(n, 192, maps, long_schedule=True, stream=True)
        mat = table[body]
        state = t.zeros(n, 2, 16, 16)
        ctx = t.zeros(n, 2, 16)
        vel = t.zeros(n, 1)
        shifts = t.randint(1, n, (192,), generator=rng)
        for start in range(0, 192, 64):
            img, target, *_ = scene(eye, q[body].repeat(64, 1), False)
            img = img.cpu().reshape(64, n, -1)
            target = target.cpu().reshape(64, n, 1)
            rows = []
            for k in range(64):
                j = start + k
                e = cue[:, j]
                h = recall(state, e)
                belief = (model.weights(ctx)[:, :, None] * h).sum(1)
                base = core.first(belief)
                u, s = us[:, j], sign[:, j]
                early = vel * mat[:, 0, :3] + 0.13 * u * s * mat[:, 1, :3]
                v = command(core.final(t.cat([belief, img[k], u, early / 0.13], 1)))
                c = remaining(u) * v
                y = (t.cat([vel, 0.13 * u * s, c * s], 1)[:, :, None] * mat).sum(1)
                touch = (2 * ((target[k] - y[:, 5:6]) / 2).sin().abs() <= 0.21).float()
                rows.append(
                    (
                        features(belief, ctx),
                        features(belief, ctx.roll(int(shifts[j]), 0)),
                        base,
                        u.long() + 1,
                        touch,
                    )
                )
                vel = y[:, 6:] * mat[:, 0, 6:7]
                obs = signals(u, early, c, y[:, 3:4])
                state, ctx = model.update(core.cell, state, e, h, obs, ctx)
            x, z, b, a, out = [t.cat(parts) for parts in zip(*rows)]
            for m, opt, data in zip(heads, opts, [x, z]):
                loss = t.nn.functional.binary_cross_entropy_with_logits(
                    (b + m(data)).gather(1, a), out
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        if (i + 1) % 100 == 0:
            print(seed, i + 1, flush=True)
    for name, m in zip(NAMES, heads):
        t.save(m.state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
