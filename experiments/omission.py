"""Credit one acquired glimpse using its omission, with no alternative render."""

import torch as t
from torch import nn
from .scale_eye import frames


def omission(x, target, read, write, r0, w0):
    """Increase in total future MSE if only the current extra observation is removed."""
    state = t.zeros_like(x[0, 0])
    trace = []
    for j in range(len(target)):
        err = t.lerp(x[0, j], state, read[j]) - target[j]
        no_read = (r0[j] - read[j]) * (state - x[0, j])
        no_write = (w0[j] - write[j]) * (x[1, j] - state)
        trace.append((err, no_read, no_write))
        state = t.lerp(state, x[1, j], write[j])
    a = b = 0
    gains = []
    for j in reversed(range(len(target))):
        err, dr, dw = trace[j]
        cost = dr * (dr + 2 * err) + dw * (a * dw + 2 * b)
        gains.append(cost.mean(-1))
        a = read[j].square() + (1 - write[j]).square() * a
        b = read[j] * err + (1 - write[j]) * b
    return t.stack(gains[::-1])


def observe(eye, f, g, mask, action):
    steps, n = action.shape
    time = t.arange(steps, device=f.device)[:, None]
    row = t.arange(n, device=f.device)[None, :]
    same = mask[action, time, row]
    looks = []
    for shift in (2, 3):
        idx = t.where(same, row, (row - shift) % n)
        pick = (action * steps + time) * n + idx
        img = frames(f[pick.flatten()], g[pick.flatten()], False)
        looks.append(eye(nn.functional.avg_pool2d(img, 8)).reshape(steps, n, 17))
    return (looks[0] - looks[1]).abs()


def selected_loss(model, x, y, target, two, full, eye, f, g, mask, seed):
    r0, w0 = two(x, y)
    pred = model(r0, w0)
    with t.no_grad(), t.random.fork_rng(devices=[0]):
        t.cuda.default_generators[0].manual_seed(seed)
        action = t.distributions.Categorical(logits=pred).sample()
        extra = observe(eye, f, g, mask, action)
        sel = action[..., None].bool()
        first = (x - y).abs()
        delta = t.where(sel, first[1], first[0])
        z = full.net((delta + extra) / 2)
        read = t.where(sel, r0, z[..., :1])
        write = t.where(sel, z[..., 1:], w0)
        truth = omission(x, target, read, write, r0, w0)
    return nn.functional.mse_loss(pred.gather(-1, action[..., None]).squeeze(-1), truth)
