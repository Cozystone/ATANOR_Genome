"""Paired developmental streams with a common first-command histogram."""

import torch as t
from torch import nn
from .modulate import load, variant, batch, recall
from .volatility import signals
from .ongoing import mechanics, remaining, command


def movement(matrix, velocity, u, v, sign):
    force = t.cat([velocity, 0.13 * u * sign, remaining(u) * v * sign], 1)
    y = (force.unsqueeze(2) * matrix).sum(1)
    return signals(u, y[:, :3], remaining(u) * v, y[:, 3:4]), y[:, 6:] * matrix[
        :, 0, 6:7
    ]


def train(seed):
    t.manual_seed(493000 + seed)
    core, maps = load(seed)
    model = variant("own_first")
    head = nn.Linear(16, 1)
    opt = t.optim.Adam([*model.parameters(), *head.parameters()])
    import copy

    other, second = copy.deepcopy((model, head))
    opt2 = t.optim.Adam([*other.parameters(), *second.parameters()])
    shifts = t.Generator().manual_seed(495000 + seed)
    gen = t.Generator().manual_seed(497000 + seed)
    table = mechanics()
    n, l = 64, 64
    count = 0
    for i in range(1000):
        cue, body, _, v, sign = batch(n, l, maps, shifts, stream=True)
        matrix = table[body]
        choices = []
        perm = t.rand(l, n, generator=gen).argsort(1)
        for lane, (m, p, o) in enumerate(((model, head, opt), (other, second, opt2))):
            state = t.zeros(n, 2, 16, 16)
            ctx = t.zeros(n, 2, 16)
            vel = t.zeros(n, 1)
            errors = []
            for j in range(l):
                e = cue[:, j]
                h = recall(state, e)
                mix = (h * m.weights(ctx).unsqueeze(-1)).sum(1)
                if lane == 0:
                    u = command(core.first(mix.detach()))
                    choices.append(u)
                else:
                    u = choices[j][perm[j]]
                obs, vel = movement(matrix, vel, u, v[:, j], sign[:, j])
                errors.append(p(mix) * u - obs[:, 1:4].sum(-1, True))
                state, ctx = m.update(core.cell, state, e, h, obs, ctx)
            loss = t.stack(errors).square().mean()
            o.zero_grad()
            loss.backward()
            o.step()
        count += int(t.stack(choices).count_nonzero())
        if (i + 1) % 250 == 0:
            print(seed, i + 1, count / ((i + 1) * n * l), flush=True)
    for name, m in [("own_first", model), ("permuted_first", other)]:
        t.save(m.state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    import sys

    train(int(sys.argv[1]))
