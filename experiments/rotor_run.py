import json, sys
import numpy as np
import torch as t
from .rotor import Rotor, bend, P, F, hit
from .terminal import Terminal
from .picture_run import (
    choose,
    read,
    stream,
    Reader,
    Feedback,
    Moments,
    features,
    view,
    frames,
    LIVE,
)
from .scale_eye import Fusion


@t.no_grad()
def run(seed, b, bank, n=128):
    base = Terminal(seed, "extend", "causal_")
    adapted = Terminal(seed, "extend", "causal_")
    eye = Fusion()
    reader = Reader()
    for m, name in [
        (base, "causal_extend"),
        (adapted, "curved"),
        (eye, "free_eye"),
        (reader, "free_reader"),
    ]:
        m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    for k, v in base.state_dict().items():
        if k.startswith(("eye.", "heads.0.")):
            assert t.equal(v, adapted.state_dict()[k])
    adapted.eye.cuda()
    eye.cuda()
    code = bank + 2 * seed + b
    t.manual_seed(590000 + code)
    paired = "--paired" in sys.argv
    arm = Rotor(b, 4 * n)
    mem, mom = Feedback(4 * n), Moments(4 * n)
    rows = []
    for i, (_, f, s, g) in enumerate(stream(code, n, 48, stable=bank == 17000)):
        if not paired:
            arm.state[n : 2 * n, 2] = 0
        signs = np.tile(s, 4)
        if paired:
            if i == 64:
                for a in [
                    arm.state,
                    mem.weights,
                    mem.inverse,
                    mom.energy,
                    mom.response,
                ]:
                    for j in range(1, 4):
                        assert np.array_equal(a[:n], a[n * j : n * (j + 1)])
                for j in (1, 3):
                    mem.weights[j * n : (j + 1) * n] = 0
                    mem.inverse[j * n : (j + 1) * n] = t.eye(16)
            if 64 <= i < 128:
                signs[2 * n :] *= -1
        start = arm.state.copy()
        img = t.nn.functional.avg_pool2d(
            frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
        )
        h = adapted.eye(img).cpu().repeat(4, 1)
        first = eye(img).cpu().repeat(4, 1)
        ask = reader.choose(
            features(first[:, None], mem, mom.modal(t.ones(4 * n, 1)))[:, 0]
        )
        second = view(eye, f, g, True).repeat(4, 1)
        key = read(reader, t.stack([first, second], 1), mem, mom, ask)
        p = mem.read(key)
        c = np.tile([-0.65, 2.5], 2 * n) if 64 <= i < 128 else np.zeros(4 * n)
        hist = h[:, :0]
        controls = []
        for j, (menu, duration) in enumerate(zip([P, P, F], [3, 3, 8])):
            u = choose(adapted, h, j, hist if j else mom.modal(p), menu)
            if j and not paired:
                sl = slice(2 * n, 3 * n)
                u[sl] = choose(base, h[sl], j, hist[sl], menu)
            raw = bend(u[:, 0].numpy().astype(float), c) * signs
            controls.append(raw)
            z = arm.advance(raw, duration)
            hist = t.cat([hist, u, t.tensor(z).float()[:, None]], 1)
        mem.update(key, p, hist[:, :2], True)
        mom.update(hist[:, :2])
        if not paired:
            mem.weights[3 * n :] = 0
            mem.inverse[3 * n :] = t.eye(16)
        target = start[:, 1] + np.tile(g, 4)
        ok = hit(target, arm.state[:, 1]).reshape(4, n)
        if "--quiet" not in sys.argv:
            j = i % 2
            LIVE.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        target[j],
                        [u[j] for u in controls],
                        0,
                        start[j].tolist(),
                    ]
                )
            )
        far = abs(g) > 0.55
        rows.append(
            [
                [
                    int(far[j::2].sum()),
                    *ok[:, j::2][:, far[j::2]].sum(1).tolist(),
                    *ok[:, j::2].sum(1).tolist(),
                ]
                for j in (0, 1)
            ]
        )
    assert np.allclose(arm.state[:, 0], 134.4)
    print(
        json.dumps(dict(seed=seed, body=b, bank=bank, time=arm.state[0, 0], rows=rows)),
        flush=True,
    )


if __name__ == "__main__":
    for seed in (1, 2):
        for b in (0, 1):
            run(seed, b, int(sys.argv[1]))
