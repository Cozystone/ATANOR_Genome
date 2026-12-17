"""Frozen-boundary probes of cue-dependent motor retention."""

import json, sys
import numpy as np
import torch as t
from .motifs_test import Feedback, Moments
from .temporal import Motor, restore_all, LIVE, grid, scene, reach


def stream(b, n, rounds=33, stable=False, with_index=False):
    r = np.random.default_rng(710031 + b)

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    a = unit(r.normal(size=(n, 4, 16)))
    v = r.normal(size=a.shape)
    other = 0.8 * a + 0.6 * unit(v - (v * a).sum(-1, keepdims=True) * a)
    signs = r.choice([-1.0, 1.0], size=(n, 4))
    for i in range(rounds):
        second = not stable and 16 <= i < 32
        for j in r.random((n, 4)).argsort(1).T:
            idx = np.arange(n), j
            f = (other if second else a)[idx] + r.normal(size=(n, 16)) * 0.05 / 4
            row = (
                i,
                t.tensor(unit(f)).float(),
                signs[idx] * (-1 if second else 1),
                r.uniform(-1, 1, n),
            )
            yield (*row, j) if with_index else row


@t.no_grad()
def run(seed, order, b, q, delta, n=256, eye=None, bank=100, sensor=None, paired=False):
    models = restore_all(seed, order)
    net = Motor()
    net.load_state_dict(
        t.load(LIVE.parent / f"motifs_{seed}_{order}.pt", weights_only=True)
    )
    if bank >= 200 and eye is not None:
        t.manual_seed(113501 + b + bank - 200)
    corr = Feedback(n)
    mom = Moments(n)
    out = {}
    for i, f, s, g in stream(b if eye is None and sensor is None else b + bank, n):
        if sensor is not None:
            f = sensor(f, g, i)
        elif eye is not None:
            from .eye import render

            f = eye(render(f, t.tensor(g), True))
        h = models[0].core(scene(g)[:, :1])[1][0]
        k = corr.read(f)
        probes = {str(i): k}
        if i == 32:
            if paired:
                probes["before"] = (before * f).sum(1, keepdim=True).float()
            probes.update(erase=t.zeros_like(k), shift=corr.read(f.roll(1, 0)))
        for name, p in probes.items():
            u = net.choose(h, mom.modal(p))
            ok, c, _, x = reach(*models, t.zeros(n, 16), g, s, q, u)
            if seed == 1 and name == str(i):
                LIVE.write_text(
                    json.dumps([float(s[0] * [5, 7.5][b]), g[0], c[0].tolist(), 0])
                )
            far = abs(g) > 0.55
            out.setdefault(name, np.zeros(6, dtype=int))[:] += [
                ok.sum(),
                n,
                ok[far].sum(),
                far.sum(),
                (p[:, 0].numpy() * s > 0).sum(),
                (u != 0).sum(),
            ]
            if i < 32:
                e = x[:, 0]
                if delta:
                    a, z = e.split(1, 1)
                    corr.weights += f * t.where(a != 0, z / a - k, 0)
                else:
                    corr.update(f, k, e, True)
                mom.update(e)
                if paired and i == 15:
                    before = corr.weights.clone()
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                body=b,
                delta=delta,
                **({} if eye is None else {"random_eye": eye.random_eye}),
                counts={k: v.tolist() for k, v in out.items()},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for d in (False, True):
        for o in range(2):
            for b, q in enumerate(grid()):
                run(int(sys.argv[1]), o, b, q, d)
