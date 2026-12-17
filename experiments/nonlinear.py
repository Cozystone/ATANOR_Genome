"""Batched independent histories: original, learned, oracle, two fixed controls."""

import json, sys
import torch as t
import numpy as np
from .response_net import ResponseNet
from .actuator import bend, grid, P, F, hit
from .picture_run import (
    Reader,
    eye,
    view,
    features,
    Feedback,
    Moments,
    stream,
    frames,
    read,
    LIVE,
)
from .scale_eye import Fusion
from .terminal import Terminal


def mapped(net, state, commands):
    u = t.as_tensor(commands).float()
    a = u.abs()[None, :, None].expand(len(state), -1, -1)
    full = net.measure(state, t.full_like(state[:, :1], float(P[-1])))
    z = net.measure(state[:, None].expand(-1, len(u), -1), a)[:, :, 0]
    return z * u.sign() * float(P[-1]) / full


def act(model, net, state, h, k, q, s, c, n):
    history = h[:, :0]
    raw = []
    issued = []
    for j, (commands, tick) in enumerate(zip((P, P, F), (2, 5, 13))):
        a = t.as_tensor(commands).float().expand(n, -1)
        estimated = mapped(net, state[0], commands)
        oracle = t.tensor(bend(commands[None], c[:n, None])).float()
        options = t.cat([a, estimated[:n], oracle, a, estimated[n:]])
        context = k if j == 0 else history
        ctx = t.cat(
            [context[:, None].expand(-1, len(commands), -1), options[:, :, None]], 2
        )
        scores = model.scores(h[:, None].expand(-1, len(commands), -1), j, ctx)
        ix = scores.argmax(1)
        intended = options.gather(1, ix[:, None])
        u = commands[ix.numpy()]
        issued.append(u)
        raw.append(bend(u, c))
        path = np.stack(raw, 1)
        pos = (path @ q[: j + 1, tick]) * s
        if j == 0:
            last = np.zeros_like(pos)
            first = t.tensor(u).float()
        obs = t.tensor(pos - last).float()[:, None]
        history = t.cat([history, intended, obs], 1)
        last = pos
    if hasattr(net, "evidence"):
        events = net.evidence(t.tensor(np.stack(issued, 1)).float(), history[:, 1::2])
    else:
        events = t.stack([first, history[:, 1]], 1).abs()
    state = net.advance(t.cat([events[n : 2 * n], events[4 * n :]])[:, None], state)[1]
    return pos, path, history[:, :2], state


@t.no_grad()
def run(seed, b, q, bank, n=128):
    model = Terminal(seed, "extend", "causal_")
    model.load_state_dict(t.load(f"runs/causal_extend_{seed}.pt", weights_only=True))
    model.eye.cuda()
    vision = Fusion().cuda()
    reader = Reader()
    expanded = "--expanded" in sys.argv
    name = "encoded" if expanded else "nonlinear"
    if any(flag in sys.argv for flag in ("--full", "--first", "--whole")):
        from .movement import MotionNet

        net = MotionNet("--first" not in sys.argv)
        name = (
            "whole"
            if "--whole" in sys.argv
            else ("allmotion" if net.full else "firstmotion")
        )
    else:
        net = ResponseNet(expanded)
    learner = name
    for m, name in [
        (vision, "free_eye"),
        (reader, "free_reader"),
        (net, name),
    ]:
        m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    code = bank + seed * 2 + b
    t.manual_seed(590000 + code)
    mem, mom = Feedback(5 * n), Moments(5 * n)
    state = t.zeros(1, 2 * n, 16)
    rows = []
    metrics = []
    for i, (_, f, s, g) in enumerate(
        stream(code, n, 48, stable=bank in (13000, 14000))
    ):
        img = t.nn.functional.avg_pool2d(
            frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
        )
        h = model.eye(img).cpu().repeat(5, 1)
        first = vision(img).cpu().repeat(5, 1)
        ask = reader.choose(
            features(first[:, None], mem, mom.modal(t.ones(5 * n, 1)))[:, 0]
        )
        second = view(vision, f, g, True).repeat(5, 1)
        key = read(reader, t.stack([first, second], 1), mem, mom, ask)
        p = mem.read(key)
        c = np.zeros(5 * n)
        if 64 <= i < 128:
            c[: 3 * n] = np.tile([-0.65, 2.5], 3 * n // 2)
        prior = mapped(net, state[0], P)[:n].numpy()
        pos, path, event, state = act(
            model, net, state, h, mom.modal(p), q, np.tile(s, 5), c, n
        )
        true = bend(P[None], c[:n, None])
        cmd = path[n : 2 * n, 0]
        metrics.append(
            [
                [
                    float(np.mean(np.abs(prior[j::2] - true[j::2]))),
                    float(np.mean(np.abs(P[None] - true[j::2]))),
                    float(np.mean(np.isclose(abs(cmd[j::2]), P[-1]))),
                ]
                for j in (0, 1)
            ]
        )
        mem.update(key, p, event, True)
        mom.update(event)
        ok = hit(np.tile(g, 5), pos).reshape(5, n)
        if seed == 1 and "--quiet" not in sys.argv:
            j = i % 2
            LIVE.write_text(
                json.dumps([float(s[j] * [5, 7.5][b]), g[j], path[n + j].tolist(), 0])
            )
        far = np.abs(g) > 0.55
        rows.append(
            [
                [int(far[j::2].sum()), *ok[:, j::2][:, far[j::2]].sum(1).tolist()]
                for j in (0, 1)
            ]
        )
    print(
        json.dumps(
            dict(
                seed=seed,
                body=b,
                bank=bank,
                rows=rows,
                metrics=metrics,
                learner=learner,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for seed in map(int, [v for v in sys.argv[2:] if v.isdigit()] or [1, 2]):
        for b, q in enumerate(grid()):
            run(seed, b, q, int(sys.argv[1]))
