"""Develop on both self-issued movements vs simultaneous yoked commands."""

import copy
import sys
import torch as t
from .modulate import load, batch, recall, variant, movement_errors
from .own_first import movement, mechanics
from .volatility import vision
from .self_motion import grid, scene, command


@t.no_grad()
def act(core, belief, matrix, vel, sign, image):
    u = command(core.first(belief))
    early = vel * matrix[:, 0, :3] + 0.13 * u * sign * matrix[:, 1, :3]
    v = command(core.final(t.cat([belief, image, u, early / 0.13], 1)))
    return u, v


def train(seed):
    t.manual_seed(493000 + seed)
    core, maps = load(seed)
    own = variant("both_moves")
    models = [own, copy.deepcopy(own)]
    opts = [t.optim.Adam(m.parameters()) for m in models]
    eye = vision(seed)
    q = grid().cuda()
    table = mechanics()
    g = t.Generator().manual_seed(515000 + seed)
    t.manual_seed(507000 + seed)
    n, l = 64, 192
    for i in range(333):
        cue, body, _, _, sign = batch(n, l, maps, long_schedule=True, stream=True)
        matrix = table[body]
        shifts = t.randint(1, n, (l,), generator=g)
        state = [t.zeros(n, 2, 16, 16) for _ in models]
        ctx = [t.zeros(n, 2, 16) for _ in models]
        vel = [t.zeros(n, 1) for _ in models]
        for start in range(0, l, 64):
            images = (
                scene(eye, q[body].repeat(64, 1), False)[0].cpu().reshape(64, n, -1)
            )
            losses = [[], []]
            for j in range(start, start + 64):
                e = cue[:, j]
                for a, m in enumerate(models):
                    h = recall(state[a], e)
                    w = m.weights(ctx[a])
                    if a == 0:
                        u, v = act(
                            core,
                            (h * w[:, :, None]).sum(1),
                            matrix,
                            vel[a],
                            sign[:, j],
                            images[j - start],
                        )
                    else:
                        u, v = (x.roll(int(shifts[j]), 0) for x in (u, v))
                    obs, vel[a] = movement(matrix, vel[a], u, v, sign[:, j])
                    risk = movement_errors(m.response_head(h), obs).mean(-1)
                    losses[a].append((w * risk).sum(1))
                    state[a], ctx[a] = m.update(core.cell, state[a], e, h, obs, ctx[a])
            for a, opt in enumerate(opts):
                opt.zero_grad()
                t.stack(losses[a]).mean().backward()
                opt.step()
                state[a], ctx[a] = state[a].detach(), ctx[a].detach()
        if (i + 1) % 50 == 0:
            print(seed, i + 1, flush=True)
    for name, m in zip(("own_pair", "yoked_pair"), models):
        t.save(m.state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
