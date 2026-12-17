"""The motor sees an image, forecast and preceding motor events only."""

import json, sys
import numpy as np
import torch as t
from .picture_touch import Shared, Touch, P, F, grid, frames
from .free_reach import hit
from .every_encounter import (
    read,
    Reader,
    features,
    eye,
    view,
    stream,
    Feedback,
    Moments,
    LIVE,
)


def choose(model, h, j, history, actions):
    a = t.as_tensor(actions, dtype=h.dtype).expand(len(h), -1)
    ctx = t.cat([history[:, None, :].expand(-1, a.size(1), -1), a[:, :, None]], 2)
    score = model.scores(h[:, None].expand(-1, a.size(1), -1), j, ctx)
    return a.gather(1, score.argmax(1, keepdim=True))


def execute(model, h, k, q, s):
    history = h[:, :0]
    commands = []
    events = []
    last = np.zeros(len(h))
    for j, (actions, tick) in enumerate(zip([P, P, F], [2, 5, 13])):
        u = choose(model, h, j, history if j else k, actions)
        commands.append(u.numpy().ravel())
        c = np.stack(commands, 1)
        pos = (c @ q[: j + 1, tick]) * s
        event = t.cat([u, t.tensor(pos - last).float()[:, None]], 1)
        events.append(event)
        history = t.cat([history, event], 1)
        last = pos
    return pos, c, t.stack(events, 1)


@t.no_grad()
def evaluate(seed, b, q, n=128, terminal=None, bank_base=7000):
    prefix = "causal_" if terminal in ("causal", "free") else ""
    name = "shared" if "--shared" in sys.argv else "touch"
    model = Shared() if name == "shared" else Touch()
    model.load_state_dict(
        t.load(f"runs/{prefix}{name}_motor_{seed}.pt", weights_only=True)
    )
    reference = None
    if terminal:
        from .terminal import Terminal

        reference = model
        model = Terminal(seed, terminal, prefix)
        stage = "extend" if terminal in ("extend", "causal", "free") else "terminal"
        model.load_state_dict(
            t.load(f"runs/{prefix}{stage}_{seed}.pt", weights_only=True)
        )
        reference.eye.cuda()
    model.eye.cuda()
    if terminal == "free":
        from .scale_eye import Fusion

        net = Fusion()
        net.load_state_dict(t.load(f"runs/free_eye_{seed}.pt", weights_only=True))
        net.cuda()
    else:
        net = eye(seed)
    reader_prefix = "free_" if terminal == "free" else ""
    reader = Reader()
    reader.load_state_dict(
        t.load(f"runs/{reader_prefix}reader_{seed}.pt", weights_only=True)
    )
    bank = bank_base + 2 * seed + b
    t.manual_seed(490000 + bank)

    def image(f, g):
        return t.nn.functional.avg_pool2d(
            frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
        )

    _, f, s, g = next(stream(bank + 500, 4096))
    image0 = image(f, g)
    h = model.eye(image0).cpu()
    pos, commands, _ = execute(model, h, t.tensor(s * q[0, 2]).float()[:, None], q, s)
    if reference is not None:
        h0 = reference.eye(image0).cpu()
        t.testing.assert_close(h0, h, atol=0, rtol=0)
        _, base, _ = execute(
            reference, h0, t.tensor(s * q[0, 2]).float()[:, None], q, s
        )
        frozen = 1 if terminal in ("extend", "causal", "free") else 2
        np.testing.assert_array_equal(base[:, :frozen], commands[:, :frozen])
    far = abs(g) > 0.55
    upper = [int(hit(g, pos)[far].sum()), int(far.sum())]
    mem, mom = Feedback(5 * n), Moments(5 * n)
    rows = []
    for _, f, s, g in stream(bank, n, 48):
        img = image(f, g)
        h = model.eye(img).cpu()
        first = net(img).cpu().repeat(5, 1)
        scale = mom.modal(t.ones(5 * n, 1))
        decision = reader.choose(features(first[:, None], mem, scale)[:, 0])
        ask = decision[:n]
        mask = t.cat(
            [ask, ask.roll(1, 0), t.zeros_like(ask), t.ones_like(ask), decision[-n:]]
        )
        second = view(net, f, g, True).repeat(5, 1)
        key = read(reader, t.stack([first, second], 1), mem, mom, mask)
        p = mem.read(key)
        pos, c, x = execute(
            model, t.cat([h.repeat(4, 1), h.roll(1, 0)]), mom.modal(p), q, np.tile(s, 5)
        )
        hits = hit(np.tile(g, 5), pos).reshape(5, n)
        if seed == 1:
            LIVE.write_text(
                json.dumps([float(s[0] * [5, 7.5][b]), g[0], c[0].tolist(), 0])
            )
        mem.update(key, p, x[:, 0], True)
        mom.update(x[:, 0])
        far = abs(g) > 0.55
        rows.append(
            [
                int(far.sum()),
                int(ask.sum()),
                *hits.sum(1).tolist(),
                *hits[:, far].sum(1).tolist(),
            ]
        )
    print(json.dumps(dict(seed=seed, body=b, upper=upper, rows=rows)), flush=True)


if __name__ == "__main__":
    for seed in map(int, [s for s in sys.argv[1:] if s != "--shared"] or [1, 2]):
        for b, q in enumerate(grid()):
            evaluate(seed, b, q)
