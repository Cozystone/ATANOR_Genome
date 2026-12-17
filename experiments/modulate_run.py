"""Paired hidden switches. Labels are confined to world and scoring."""

import json, sys
from pathlib import Path
import numpy as np
import torch as t
from .modulate import variant, Modulator, load, cues, recall
from .surface_map import rotation, wiring, paired_render
from .surface_state import read
from .volatility import vision, signals
from .self_motion import grid, scene, remaining, command, Rotor, hit, LIVE, frames


class HalfWrite(Modulator):
    def writes(self, context):
        return context.new_full(context.shape[:2], 0.5)


@t.no_grad()
def run(seed, b, name="modulate", audit=None, matched=False, fork=None):
    bank = 494000 + 2 * seed + b
    if matched:
        bank = 513000 + seed
    core, maps = load(seed)
    from .calibrate import NAMES, features, head

    correction = None
    if name in NAMES:
        correction = head()
        correction.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
        name = "own_pair"
    muted = name == "muted"
    if muted:
        name = "prospective"
    model = HalfWrite() if name == "half" else variant(name)
    if name == "half":
        name = "competitive"
    model.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    if muted:
        model.muted = True
    eye = vision(seed)
    t.manual_seed(bank)
    rng = np.random.default_rng(bank)
    n = 256
    N = n * 10
    idx = np.arange(n)
    q = grid()[b].expand(n, -1).cuda()
    if matched:
        from .gear_audit import shared_scene

        q = grid()[b if matched == "hard" else 0].expand(n, -1).cuda()
    arm = Rotor(b, N)
    state = t.zeros(N, 2, 16, 16)
    ctx = t.zeros(N, 2, 17 if hasattr(model, "innovation") else 16)
    patterns = rotation(t.randn(2, n, 4, 4))
    roles = rng.random((n, 2, 4)).argsort(2) < 2
    fixed = rng.choice([-1.0, 1.0], (n, 2, 4))
    mix = wiring()
    with t.random.fork_rng(devices=[0]):
        t.cuda.manual_seed(bank + 10000)
        img = eye(
            t.nn.functional.avg_pool2d(
                frames(
                    t.nn.functional.normalize(t.randn(n, 16, device="cuda")),
                    q[:, 2] * 0.26,
                    True,
                ),
                8,
            )
        ).cpu()

    def probe():
        gen = t.Generator().manual_seed(bank + 20000)
        correct = np.zeros((5, 2))
        for o in range(2):
            for j in range(4):
                pair = [
                    patterns[f, idx, j if f == o else t.randint(4, (n,), generator=gen)]
                    for f in range(2)
                ]
                e = cues(paired_render(*pair, t.randn(n, 8, generator=gen), mix), maps)[
                    :, o
                ]
                h = read(
                    state.reshape(5, 2, n, 2, 16, 16)[:, o, :, o].reshape(-1, 16, 16),
                    e.repeat(5, 1),
                )
                y = (
                    command(
                        core.final(t.cat([h, img.repeat(5, 1), t.zeros(5 * n, 4)], 1))
                    )
                    .numpy()
                    .reshape(5, n)
                )
                correct[:, o] += ((y == fixed[:, o, j]) & ~roles[:, o, j]).sum(1)
        return (correct / (2 * n)).tolist()

    probes = []
    hits = []
    weights = []
    writes = []
    idle = []
    for i in range(192):
        if i in (64, 128):
            probes.append(probe())
        items = rng.integers(4, size=(2, n))
        raw = paired_render(
            *[patterns[f, idx, items[f]] for f in range(2)], t.randn(n, 8), mix
        )
        e = cues(raw, maps).repeat(10, 1, 1)
        signs = np.where(
            roles[idx, np.arange(2)[:, None], items],
            rng.choice([-1.0, 1.0], (2, n)),
            fixed[idx, np.arange(2)[:, None], items],
        )
        order = np.arange(2) ^ int(64 <= i < 128)
        sign = np.tile(signs[order].ravel(), 5)
        h = recall(state, e)
        w = model.weights(ctx)
        if model.tied and i:
            assert t.equal(w[: 2 * n], previous_write)
        if not matched and fork is None:
            w.view(5, 2 * n, 2)[1:4] = t.tensor([[0.5, 0.5], [1.0, 0], [0, 1]])[:, None]
        weights.append(
            t.stack(
                [w.view(5, 2, n, 2)[:, o, :, f].mean(1) for o, f in enumerate(order)], 1
            ).tolist()
        )
        belief = (w[:, :, None] * h).sum(1)
        logits = core.first(belief)
        if correction is not None:
            logits[: 2 * n] += correction(features(belief[: 2 * n], ctx[: 2 * n]))
        u = command(logits)
        if fork is not None:
            assert not matched and name == "own_pair" and correction is None
            fork.before(i, u, arm.state, state, ctx)
        start = arm.state.copy()
        a = 0.13 * u.numpy().ravel() * sign
        trace = []
        arm.advance(a, 3, trace)
        early = t.tensor(trace[0], dtype=t.float32)
        image, g, _, _ = (
            shared_scene(eye, q, b if matched == "hard" else None)
            if matched
            else scene(eye, q, True)
        )
        target = start[:, 1] + np.tile(g.cpu().numpy().ravel(), 10)
        c = remaining(u) * command(
            core.final(t.cat([belief, image.cpu().repeat(10, 1), u, early / 0.13], 1))
        )
        applied = c.numpy().ravel() * sign
        response = t.tensor(arm.advance(applied, 3), dtype=t.float32)[:, None]
        arm.advance(applied, 8)
        hits.append(hit(target, arm.state[:, 1]).reshape(5, 2, n).sum(2).tolist())
        if fork is not None:
            fork.after(i, hit(target, arm.state[:, 1]), u)
        if audit is not None:
            audit(
                core,
                start[: 2 * n],
                h[: 2 * n],
                belief[: 2 * n],
                image.cpu(),
                order,
                sign[: 2 * n],
                target[: 2 * n],
                arm.state[: 2 * n],
                u[: 2 * n],
            )
        obs = signals(u, early, c, response)
        if hasattr(model, "response_head"):
            from .modulate import movement_errors

            diff = movement_errors(model.response_head(h[: 2 * n]), obs[: 2 * n])[
                ..., 1
            ]
            gap = (diff[:, 0] - diff[:, 1]).abs()
            mask = u[: 2 * n, 0] == 0
            idle.append(
                [int(mask.sum()), float(gap[mask].sum()), int((mask & (gap > 0)).sum())]
            )
        if matched:
            obs[2 * n : 4 * n, 1:4] *= [1.5, 2 / 3][b]
            obs[2 * n : 4 * n, 5] *= [1.5, 2 / 3][b]
        for sl, full in [
            (slice(0, (8 if fork is not None else 4 if matched else 2) * n), False),
            (slice((8 if fork is not None else 4 if matched else 2) * n, None), True),
        ]:
            state[sl], ctx[sl] = model.update(
                core.cell, state[sl], e[sl], h[sl], obs[sl], ctx[sl], full
            )
        z = model.writes(ctx[: 2 * n]).reshape(2, n, 2)
        if model.tied:
            previous_write = z.reshape(2 * n, 2)
        writes.append([z[o, :, f].mean().item() for o, f in enumerate(order)])
        if "--live" in sys.argv:
            LIVE.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        target[0],
                        [a[0], applied[0], applied[0]],
                        0,
                        start[0].tolist(),
                    ]
                )
            )
        if i < 191:
            arm.advance(np.zeros(N), 14)
    assert np.allclose(arm.state[:, 0], 268.1)
    result = dict(bank=bank, hits=hits, weights=weights, probes=probes, writes=writes)
    if idle:
        result["idle"] = idle
    return result


def score(data):
    a, b, c = [np.mean(data["hits"][i : i + 24], 0) / 256 for i in (40, 104, 168)]
    w = np.stack([np.mean(data["weights"][i : i + 24], 0)[0] for i in (40, 104, 168)])
    p, r = np.array(data["probes"])
    early = np.mean(data["hits"][128:136], 0) / 256
    ok = (
        (b[0] >= 0.8)
        & (c[0] >= 0.8)
        & (b[0] - b[1] >= 0.03)
        & (c[0] - c[1] >= 0.03)
        & (c[0] >= a[0] - 0.03)
        & (w.min(0) >= 0.75)
        & (r[0] >= 0.8)
        & (r[0] >= p[0] - 0.05)
        & (r[0] - r[4] >= 0.1)
    )
    return ok, np.stack([a[0], b[0], c[0], b[1], c[1], early[0], *w, p[0], r[0], r[4]])


if __name__ == "__main__":
    name = (
        "competitive"
        if "--competitive" in sys.argv
        else "recurring"
        if "--recurring" in sys.argv
        else "modulate"
    )
    if "--interaction" in sys.argv:
        name = "interaction"
    if "--half" in sys.argv:
        name = "half"
    if "--shared" in sys.argv:
        assert name in ("competitive", "interaction")
        name = "shared_" + name
    for key in ("own_first", "permuted_first", "local_error", "swapped"):
        if "--" + key in sys.argv:
            name = key
    for key in ("stop_local_error", "stop_shared_competitive"):
        if "--" + key in sys.argv:
            name = key
    for key in (
        "risk_local_error",
        "risk_shared_competitive",
        "risk_relative",
        "risk_misassigned",
    ):
        if "--" + key in sys.argv:
            name = key
    for key in ("prospective", "exchanged", "muted"):
        if "--" + key in sys.argv:
            name = key
    for key in ("persistent", "immediate"):
        if "--" + key in sys.argv:
            name = key
    if "--uncertain" in sys.argv:
        name = "uncertain"
    for key in (
        "continued",
        "segmented",
        "agreement",
        "crossed",
        "self_weight",
        "random_weight",
    ):
        if "--" + key in sys.argv:
            name = key
    for key in (
        "both_moves",
        "first_only",
        "renewal",
        "periodic",
        "calibrated",
        "displaced",
        "own_pair",
        "yoked_pair",
    ):
        if "--" + key in sys.argv:
            name = key
    folder = Path("results") / name
    folder.mkdir(exist_ok=True)
    for seed in (1, 2):
        for b in (0, 1):
            data = run(seed, b, name)
            (folder / f"{seed}_{b}.json").write_text(json.dumps(data))
            ok, m = score(data)
            print(seed, b, ok, m.T.round(3), flush=True)
