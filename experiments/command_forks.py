"""Intervene on a command, then transplant only the body estimate."""

import json, sys
import numpy as np
import torch as t
from .nonlinear import (
    run,
    grid,
    P,
    F,
    frames,
    view,
    read,
    features,
    mapped,
    bend,
    hit,
    LIVE,
)


def step(model, net, state, h, k, q, s, c, force=None):
    hist = h[:, :0]
    commands = []
    last = 0
    for j, (menu, end) in enumerate(zip([P, P, F], [2, 5, 13])):
        a = mapped(net, state, menu)
        ctx = k if j == 0 else hist
        seq = t.cat([ctx[:, None].expand(-1, len(menu), -1), a[:, :, None]], 2)
        scores = model.scores(h[:, None].expand(-1, len(menu), -1), j, seq)
        ix = scores.argmax(1)
        if j == 0:
            original = ix
            if force is not None:
                ix = force
        commands.append(menu[ix.numpy()])
        raw = np.stack(commands, 1)
        pos = (bend(raw, c[:, None]) @ q[: j + 1, end]) * s
        hist = t.cat(
            [hist, a.gather(1, ix[:, None]), t.tensor(pos - last).float()[:, None]], 1
        )
        last = pos
    event = net.evidence(t.tensor(raw).float(), hist[:, 1::2])
    return original, pos, net.advance(event[:, None], state[None])[1][0]


def fork(model, net, state, h, k, q, s, g, c, nxt, vision, reader, mem, mom):
    n = len(g)
    _, f, s2, g2 = nxt
    img = t.nn.functional.avg_pool2d(
        frames(f.cuda(), t.tensor(g2, device="cuda"), True), 8
    )
    h2 = model.eye(img).cpu()
    first = vision(img).cpu().repeat(5, 1)
    ask = reader.choose(
        features(first[:, None], mem, mom.modal(t.ones(5 * n, 1)))[:, 0]
    )
    key = read(
        reader,
        t.stack([first, view(vision, f, g2, True).repeat(5, 1)], 1),
        mem,
        mom,
        ask,
    )
    k2 = mom.modal(mem.read(key))[:n]

    def expand(x):
        return (
            x.repeat_interleave(len(P), 0)
            if isinstance(x, t.Tensor)
            else np.repeat(x, len(P))
        )

    results = []
    for curve in [c, np.zeros(n)]:
        cc = expand(curve)
        old, pos, updated = step(
            model,
            net,
            expand(state),
            expand(h),
            expand(k),
            q,
            expand(s),
            cc,
            t.arange(len(P)).repeat(n),
        )
        idx = old.view(n, -1)[:, 0].numpy()
        _, pos2, _ = step(
            model, net, updated, expand(h2), expand(k2), q, expand(s2), cc
        )
        now = hit(expand(g), pos).reshape(n, -1)
        later = hit(expand(g2), pos2).reshape(n, -1)
        u = t.tensor(P).float().abs().expand(len(cc), -1)
        pred = net.measure(updated[:, None].expand(-1, len(P), -1), u[:, :, None])[
            :, :, 0
        ].numpy()
        err = (
            np.abs(pred - np.abs(bend(P[None], cc[:, None]) * q[0, 2]))
            .mean(1)
            .reshape(n, -1)
        )
        at = lambda x: x[np.arange(n), idx]
        improve = (now >= at(now)[:, None]) & later & (~at(later)[:, None])
        joint = improve & (err < at(err)[:, None])
        results.append(
            [
                n,
                int(at(now).sum()),
                int(at(later).sum()),
                int(improve.any(1).sum()),
                int(joint.any(1).sum()),
                float(at(err).mean()),
                float(err.min(1).mean()),
            ]
        )
    return results


if __name__ == "__main__":
    sys.argv.append("--full")
    for seed in (1, 2):
        for b, q in enumerate(grid()):
            result = run(seed, b, q, int(sys.argv[1]), 256, fork)
            print(json.dumps(dict(seed=seed, body=b, counts=result)), flush=True)
