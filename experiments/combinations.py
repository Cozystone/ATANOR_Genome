"""Balanced factorial surfaces. Indices and signs stay in the world."""

import numpy as np


def world(n, seed):
    r = np.random.default_rng(seed)
    perm = r.random((n, 4)).argsort(1)
    effects = np.where(r.random((n, 2, 4)).argsort(2) < 2, 1.0, -1.0)

    def pair(ids):
        a = ids % 4
        return np.stack([a, perm[np.arange(n)[:, None], (a + ids // 4) % 4]], 2)

    held = pair(np.broadcast_to(np.arange(4), (n, 4)))
    seen = pair(
        np.concatenate([4 + r.random((n, 12)).argsort(1) for _ in range(16)], 1)
    )
    return seen, held, effects


def check():
    a, b, s = world(256, 518000)
    for i in range(len(a)):
        old = set(map(tuple, a[i]))
        new = set(map(tuple, b[i]))
        assert not old & new and len(old) == 12 and len(new) == 4
        for f in (0, 1):
            assert np.array_equal(np.bincount(a[i, :, f]), [48] * 4)
            assert s[i, f, b[i, :, f]].sum() == 0
    print(
        "256 worlds: 12 seen, 4 disjoint, balanced effects, ideal sign 1, constant .5"
    )


if __name__ == "__main__":
    check()


def trial(seed, gear, novel=False, mode=None, audit=None):
    import torch as t
    import json, sys
    from pathlib import Path
    from .modulate import load, variant, cues, recall
    from .surface_map import rotation, paired_render, wiring
    from .self_motion import grid, scene, frames, command, remaining, Rotor, hit, LIVE
    from .volatility import vision, signals

    n = 256
    bank = 518000 + 2 * seed + gear
    seen, held, effects = world(n, bank)
    core, maps = load(seed)
    model = variant("own_pair")
    model.load_state_dict(t.load(f"runs/own_pair_{seed}.pt", weights_only=True))
    eye = vision(seed)
    t.manual_seed(bank)
    patterns = rotation(t.randn(2, n, 4, 4))
    from .views import Views

    views = Views(n, bank, mode) if mode else None
    mix = t.eye(16) if views else wiring(novel)
    idx = np.arange(n)
    q = grid()[gear].expand(n, -1).cuda()
    pos = eye(
        t.nn.functional.avg_pool2d(
            frames(
                t.nn.functional.normalize(t.randn(n, 16, device="cuda")),
                q[:, 2] * 0.26,
                True,
            ),
            8,
        )
    ).cpu()
    arm = Rotor(gear, 2 * n)
    fork = Rotor(gear, 6 * n)
    state = t.zeros(2 * n, 2, 16, 16)
    ctx = t.zeros(2 * n, 2, 16)
    report = []

    def exchange(x):
        return x.reshape(2, n, *x.shape[1:]).roll(1, 1).reshape_as(x)

    for i in range(192):
        order = np.arange(2) ^ int(64 <= i < 128)
        for j in range(-1, 4 if i % 64 == 63 else 0):
            test = j >= 0
            k = 3 if test else 1
            a = fork if test else arm
            if test:
                a.state = np.tile(arm.state, (3, 1))
            ids = held[:, j] if test else seen[:, i]
            raw = paired_render(
                *[patterns[f, idx, ids[:, f]] for f in range(2)], t.randn(n, 8), mix
            )
            if views:
                x, y = views.observe(raw)
                e = views.encode(x, y, maps, test)
                if not test:
                    views.update(x, y)
            else:
                e = cues(raw, maps).repeat(2 * k, 1, 1)
            signs = np.stack([effects[idx, f, ids[:, f]] for f in range(2)])
            sign = np.tile(signs[order].flatten(), k)

            def lanes(x):
                return t.cat([x, t.zeros_like(x), exchange(x)]) if test else x

            h = recall(lanes(state), e)
            w = model.weights(lanes(ctx))
            belief = (w[:, :, None] * h).sum(1)
            u = command(core.first(belief))
            start = a.state.copy()
            pulse = 0.13 * u.numpy().ravel() * sign
            tr = []
            a.advance(pulse, 3, tr)
            early = t.tensor(tr[0], dtype=t.float32)
            img, g, *_ = scene(eye, q, True)
            goal = start[:, 1] + np.tile(g.cpu().numpy().ravel(), 2 * k)

            def decide(x, image, feedback):
                return command(
                    core.final(t.cat([x, image.repeat(2 * k, 1), feedback], 1))
                )

            c = remaining(u) * decide(belief, img.cpu(), t.cat([u, early / 0.13], 1))
            force = c.numpy().ravel() * sign
            response = t.tensor(a.advance(force, 3), dtype=t.float32)[:, None]
            a.advance(force, 8)
            if test:
                zero = t.zeros(6 * n, 4)
                readout = decide(belief, pos, zero).numpy().ravel()
                old = h[t.arange(6 * n), t.arange(6 * n) // n % 2]
                original = decide(old, pos, zero).numpy().ravel()
                if audit is not None:
                    audit(i, h, w, signs, decide, pos, zero)
                conflict = np.tile(signs[0] != signs[1], 6)
                metrics = [
                    readout == sign,
                    hit(goal, a.state[:, 1]),
                    original == np.tile(signs.ravel(), 3),
                    conflict,
                    conflict & (readout == sign),
                    u.numpy().ravel() == 0,
                ]
                report.append(np.stack(metrics, 1).reshape(3, 2, n, -1).sum(2))
            else:
                state, ctx = model.update(
                    core.cell, state, e, h, signals(u, early, c, response), ctx
                )
                if "--live" in sys.argv:
                    LIVE.write_text(
                        json.dumps(
                            [
                                [5, 7.5][gear],
                                goal[0],
                                [pulse[0], force[0], force[0]],
                                0,
                                start[0].tolist(),
                            ]
                        )
                    )
                arm.advance(np.zeros(2 * n), 14)
    folder = Path("results/remixed" if novel else "results/combinations")
    if mode:
        folder = Path("results") / mode
    folder.mkdir(exist_ok=True)
    arr = np.array(report).reshape(3, 4, 3, 2, 6).sum(1)
    path = folder / f"{seed}_{gear}.json"
    if audit is not None:
        np.testing.assert_array_equal(arr, json.loads(path.read_text()))
        return
    path.write_text(json.dumps(arr.tolist()))
    print(seed, gear, (arr[:, 0, :, :3] / 1024).round(3), flush=True)


if __name__ == "__main__":
    import torch, sys

    with torch.no_grad():
        for gear in (0, 1):
            mode = next(
                (
                    m
                    for m in ("two_views", "paired_views", "lag_views", "clean_views")
                    if "--" + m in sys.argv
                ),
                None,
            )
            trial(int(sys.argv[1]), gear, "--novel" in sys.argv, mode)
