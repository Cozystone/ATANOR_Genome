"""Contact-world motor entry. Simulator internals are evaluator/viewer only."""

from pathlib import Path
import json, sys, time
import numpy as np
import torch as t
from torch import nn
from .contact_world.world import ContactWorld, REGIMES, MODEL
from .contact_world.evaluator import tally, pool
from .modulate import load, variant, recall, cues


class Bridge(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.core, self.maps = load(seed)
        self.mod = variant("own_pair")
        self.mod.load_state_dict(t.load(f"runs/own_pair_{seed}.pt", weights_only=True))
        self.mod.requires_grad_(False)
        self.sensor = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 16))

    def forward(self, x, state, ctx):
        e = cues(x[:, :64].reshape(-1, 16, 4).mean(2), self.maps)
        h = recall(state, e)
        belief = (self.mod.weights(ctx)[:, :, None] * h).sum(1)
        return self.core.first(belief + self.sensor(x)), e, h


def burst(world, u, view=None):
    frames = []
    for j in range(8):
        sense, body, done = world.step(float(u) if j < 3 else 0.0)
        frames.append(np.concatenate((sense, body)))
        if view and view.is_running():
            view.sync()
            time.sleep(0.012)
        if done:
            break
    return frames, done


def rollout(seed, net, mode, regime=None, live=False):
    train = mode == "train"
    n = 64 if train else 32
    worlds = [ContactWorld(regime or REGIMES[i % 3]) for i in range(n)]
    first = 730000 if train else 720000

    def start(i, s):
        return np.concatenate(worlds[i].reset(s)[:2])

    x = t.tensor(np.stack([start(i, first + i) for i in range(n)]))
    state = t.zeros(n, 2, 16, 16)
    ctx = t.zeros(n, 2, 16)
    active = np.ones(n, bool)
    opt = (
        t.optim.Adam([p for p in net.parameters() if p.requires_grad])
        if train
        else None
    )
    view = None
    if live:
        import mujoco.viewer

        view = mujoco.viewer.launch_passive(
            MODEL, worlds[0].data, show_left_ui=False, show_right_ui=False
        )
        view.cam.distance = 3.8
        view.cam.elevation = -65
    try:
        for tick in range(999 if train else 150):
            if not active.any():
                break
            logits, e, h = net(x.clone(), state, ctx)
            action = t.randint(3, (n,)) if train else logits.argmax(1)
            obs = t.zeros(n, 6)
            target = t.zeros(n)
            end = np.zeros(n, bool)
            for i in np.flatnonzero(active):
                seq, end[i] = burst(
                    worlds[i], action[i].item() - 1, view if i == 0 else None
                )
                frame = np.stack(seq)
                target[i] = float(frame[4:, 68].any())
                vel = frame[:3, 67]
                obs[i] = t.tensor(
                    [
                        action[i].item() - 1,
                        *np.pad(vel, (0, 3 - len(vel))),
                        frame[-1, 68],
                        frame[:, 71].sum(),
                    ],
                    dtype=t.float32,
                )
                x[i] = t.from_numpy(seq[-1])
            if train:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits.gather(1, action[:, None]).flatten(), target
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                if tick % 250 == 0:
                    print(seed, tick, loss.item(), flush=True)
            state, ctx = net.mod.update(net.core.cell, state, e, h, obs, ctx)
            if mode == "cleared":
                state.zero_()
                ctx.zero_()
            if train:
                for i in np.flatnonzero(end):
                    x[i] = t.from_numpy(start(i, first + (tick + 1) * n + i))
                state[end] = 0
                ctx[end] = 0
            else:
                active[end] = False
    finally:
        if view:
            view.close()
    if not train:
        rows = [tally(w) for w in worlds]
        data = pool(rows)
        data["any_fruit"] = sum(bool(r["good"] + r["bad"]) for r in rows)
        return data


def run(seed, live, adapt=False):
    t.manual_seed(520000 + seed)
    net = Bridge(seed)
    net.core.first.requires_grad_(adapt)
    root = Path("results/contact_adapt" if adapt else "results/contact_entry")
    root.mkdir(exist_ok=True)
    results = {}
    for mode in ("initial", "learned", "cleared"):
        if mode == "learned":
            rollout(seed, net, "train")
            if adapt:
                t.save(
                    (net.sensor.state_dict(), net.core.first.state_dict()),
                    f"runs/contact_adapt_{seed}.pt",
                )
            else:
                t.save(net.sensor.state_dict(), f"runs/contact_sensor_{seed}.pt")
        results[mode] = {}
        with t.no_grad():
            for regime in REGIMES:
                row = rollout(
                    seed,
                    net,
                    mode,
                    regime,
                    live and mode == "learned" and regime == "volatile",
                )
                results[mode][regime] = row
                print(
                    seed,
                    mode,
                    regime,
                    [row[k] for k in ("any_fruit", "good", "bad", "checks", "died")],
                    flush=True,
                )
        (root / f"{seed}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(int(sys.argv[1]), "--live" in sys.argv, "--adapt" in sys.argv)
