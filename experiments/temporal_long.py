import json, sys
import numpy as np
import torch as t
from .temporal import Motor, restore_all, grid, LIVE, scene, encode, reach


@t.no_grad()
def test(seed, order, prefix):
    models = restore_all(seed, order)
    m = Motor()
    m.load_state_dict(
        t.load(LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True)
    )
    for b, q in enumerate(grid()):
        rng = np.random.default_rng(441000 + b)
        state = t.zeros(1, 768, 16)
        initial = np.tile(np.repeat([-1, 1], 128), 3)
        from .motifs_test import Feedback, Moments

        corr = Feedback(768)
        moments = Moments(768)
        rows = []
        for i in range(32):
            g = np.tile(rng.uniform(-1, 1, 128), 6)
            s = initial * np.repeat([1, (-1) ** i, (-1) ** (i // 2)], 256)
            k = m.effect(state[0])
            h = models[0].core(scene(g)[:, :1])[1][0]
            if "--modal" in sys.argv:
                k = k + corr.read(state[0])
            u = m.choose(h, moments.modal(k) if "--modal" in sys.argv else k)
            ok, _, _, x = reach(*models, t.zeros(len(g), 16), g, s, q, u)
            if "--modal" in sys.argv:
                moments.update(x[:, 0])
                corr.update(state[0], k, x[:, 0], True)
            state = m.cell(encode(x)[:, None], state)[1]
            far = abs(g) > 0.55
            rows.append(
                np.stack([ok, ok & far, far, k[:, 0].numpy() * s > 0], 1)
                .reshape(3, 256, 4)
                .sum(1)
                .tolist()
            )
        print(json.dumps(dict(seed=seed, order=order, body=b, counts=rows)), flush=True)


def summarize(path):
    r = list(map(json.loads, open(path)))
    assert sorted((x["seed"], x["order"], x["body"]) for x in r) == [
        (s, j, b) for s in range(1, 7) for j in range(2) for b in (0, 1)
    ]
    a = np.array([x["counts"] for x in r])
    v = a[:, 3:].sum(1)
    scores = np.stack(
        [v[:, :, 0] / (29 * 256), v[:, :, 1] / v[:, :, 2], v[:, :, 3] / (29 * 256)], -1
    )
    for b in range(2):
        mask = [x["body"] == b for x in r]
        print(
            "body",
            b,
            "initial full",
            np.round(a[mask, :3, :, 0].mean((0, 1)) / 256, 3),
            "full/far/direction",
            np.round(scores[mask].mean(0), 3),
        )
    for n in (2, 3):
        good = (scores[:, :n, :2] >= [0.85, 0.8]).all((1, 2))
        print(
            n,
            "patterns",
            [
                s
                for s in range(1, 7)
                if all(good[i] for i, x in enumerate(r) if x["seed"] == s)
            ],
        )


if __name__ == "__main__":
    if sys.argv[1].endswith(".jsonl"):
        summarize(sys.argv[1])
    else:
        for seed in range(1, 7):
            for order in (0, 1):
                test(seed, order, sys.argv[1])
