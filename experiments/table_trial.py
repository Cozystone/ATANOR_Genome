"""Frozen motor predictions compete across the three visible surfaces."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch as t
from .table_world import Table
from .surface_map import rotation, wiring, paired_render
from .modulate import load, variant, cues, recall
from .self_motion import frames, command, remaining
from .volatility import signals, vision


@t.no_grad()
def run(seed, live):
    core, maps = load(seed)
    model = variant("own_pair")
    model.load_state_dict(t.load(f"runs/own_pair_{seed}.pt", weights_only=True))
    eye = vision(seed)
    t.manual_seed(519000 + seed)
    rng = np.random.default_rng(519000 + seed)
    n = 16
    patterns = rotation(t.randn(2, n, 4, 4))
    effects = np.where(rng.random((n, 2, 4)).argsort(2) < 2, 1.0, -1.0)
    sim = Table()
    view = None
    if live:
        import mujoco.viewer

        view = mujoco.viewer.launch_passive(
            sim.m, sim.d, show_left_ui=False, show_right_ui=False
        )
        view.cam.distance = 3.4
        view.cam.elevation = -55
        view.cam.azimuth = 90
    state = t.zeros(n * 3, 2, 16, 16)
    ctx = t.zeros(n * 3, 2, 16)
    r = np.arange(3 * n)
    records = []
    try:
        for i in range(192):
            ids = rng.integers(4, size=(2, n, 3))
            side = rng.choice([-1.0, 1.0], (n, 3))
            raw = paired_render(
                *[patterns[f, np.arange(n)[:, None], ids[f]] for f in range(2)],
                t.randn(n, 3, 8),
                wiring(),
            )
            e = cues(raw, maps).repeat(3, 1, 1, 1)
            state[n : 2 * n] = 0
            ctx[n : 2 * n] = 0
            h = t.einsum("blkd,bkdh->blkh", e, state)
            belief = (model.weights(ctx)[:, None, :, None] * h).sum(2)
            scores = core.first(belief)
            choice = scores.amax(2).argmax(1).numpy()
            choice[2 * n :] = rng.integers(3, size=n)
            u = command(scores[r, choice])
            factor = (r % n) % 2 ^ int(64 <= i < 128)
            sign = effects[r % n, factor, ids[factor, r % n, choice]]
            target = t.tensor(side[r % n, choice] * 0.5, device="cuda", dtype=t.float32)
            texture = t.nn.functional.normalize(
                t.randn(n, 3, 16, device="cuda"), dim=2
            ).repeat(3, 1, 1)
            img = eye(
                t.nn.functional.avg_pool2d(frames(texture[r, choice], target, True), 8)
            ).cpu()
            early = []
            mids = []
            for b, j in enumerate(choice):
                sim.start(side[b % n])
                show = view if b == 0 and view and view.is_running() else None
                early.append(sim.move(j, 0.13 * u[b, 0].item() * sign[b], 3, show))
                mids.append(
                    (sim.d.qpos.copy(), sim.d.qvel.copy(), sim.d.qacc_warmstart.copy())
                )
            early = t.tensor(np.array(early), dtype=t.float32)
            c = remaining(u) * command(
                core.final(t.cat([belief[r, choice], img, u, early / 0.13], 1))
            )
            response = []
            hits = []
            for b, j in enumerate(choice):
                sim.start(side[b % n])
                sim.d.qpos[:], sim.d.qvel[:], sim.d.qacc_warmstart[:] = mids[b]
                sim.d.time = 0.15
                show = view if b == 0 and view and view.is_running() else None
                delta = sim.move(j, c[b, 0].item() * sign[b], 11, show)
                response.append(delta[:3].sum())
                hits.append(int(side[b % n, j] * sim.d.qpos[8 * j + 1] - 0.5 > 0.01))
            obs = signals(u, early, c, t.tensor(response, dtype=t.float32)[:, None])
            state, ctx = model.update(
                core.cell, state, e[r, choice], h[r, choice], obs, ctx
            )
            records.append(
                np.stack([hits, choice, u.flatten().numpy()], 1)
                .astype(int)
                .reshape(3, n, 3)
            )
            if live and view.is_running():
                time.sleep(0.05)
    finally:
        if view:
            view.close()
    root = Path("results/table")
    root.mkdir(exist_ok=True)
    a = np.array(records)
    (root / f"{seed}.json").write_text(json.dumps(a.tolist(), separators=(",", ":")))
    print(
        seed,
        [a[i : i + 24, :, :, 0].mean((0, 2)) for i in (40, 104, 168)],
        [a[i : i + 8, :, :, 0].mean((0, 2)) for i in (64, 128)],
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), "--live" in sys.argv)
