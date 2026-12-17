"""MuJoCo social-world evaluation. Hidden fields are used only to fork and score."""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

from .consequence import torque
from .social_loop import Agent
from .social_world.evaluator import pool, tally
from .social_world.preflight import VARIANTS
from .social_world.seeds import DEV_FIRST
from .social_world.world import GAP, MODEL, OTHER_AT, SocialWorld


class Body:
    def __init__(self):
        self.trace = np.zeros((30, 3), np.float32)
        self.d = np.zeros(30, np.float32)
        self.h = t.zeros(1, 1, 32)
        self.j = 29
        self.errors = []
        self.shadow = t.zeros_like(self.h)
        self.last = None

    def act(self, m, x, body, mode):
        if mode == "color":
            x = np.concatenate((x[32:64], x[:32], x[64:]))
        self.trace[self.j] = np.array(
            [x[:32].sum(), x[32:64].sum(), x[OTHER_AT:].sum()]
        ) / (0.1 * 32 / (2 * np.pi) ** 0.5)
        self.d[self.j] = body[1]
        self.j = (self.j + 1) % 30
        if self.last is None or self.j == 0:
            if self.last is not None:
                old, prior, a = self.last
                value = t.tensor(
                    [[float(self.d.sum() - 30 * np.median(self.d))]], dtype=t.float32
                )
                if hasattr(self, "previous"):
                    self.errors.append([(x - float(value)) ** 2 for x in self.previous])
                if hasattr(self, "other_last"):
                    z2, p2 = self.other_last
                    _, self.shadow = m.peer.update(z2, p2, a, value, self.shadow)
                _, self.h = m.update(old, prior, a, value, self.h)
            c, b = m.encode(
                t.from_numpy(x[:64]).reshape(1, 1, 2, 32),
                t.from_numpy(self.trace)[None, None],
            )
            r = m.read(c, b, self.h)
            if mode == "base":
                r = t.zeros_like(r)
            if mode == "stale" and self.last is not None:
                r = m.read(c, b, self.oldh)
            closed = getattr(m, "closed", False)
            if hasattr(m, "peer") and closed:
                z2, b2 = m.peer.encode(
                    t.from_numpy(x[:64]).reshape(1, 1, 2, 32),
                    t.from_numpy(self.trace)[None, None],
                )
                other = m.peer.score(b2, m.peer.read(z2, b2, self.shadow))
                self.other_last = z2, other
                ix = m.score(b, r).argmax()
                self.previous = [float(q.flatten()[ix]) for q in (m.score(b, r), other)]
            elif hasattr(m, "peer"):
                _, other = m.peer.encode(
                    t.from_numpy(x[:64]).reshape(1, 1, 2, 32),
                    t.from_numpy(self.trace)[None, None],
                )
                alt = m.read(c, other, self.h)
                ix = m.score(b, r).argmax()
                self.previous = [float(m.score(b, q).flatten()[ix]) for q in (r, alt)]
                if mode == "exchange":
                    r = alt
            self.oldh = self.h
            a = m.score(b, r).argmax(-1)
            prior = b
            if closed:
                prior = other if mode == "exchange" else m.score(b, r)
            self.last = c, prior, a
            self.action = int(a)
            self.step = 0
        v = torque(self.action, self.step)
        self.step += 1
        return v


def branches(w, out, actor, m):
    data = {}
    k = w._h.k
    for name, change in VARIANTS.items():
        sim = w.fork(**change)
        a = copy.deepcopy(actor)
        o = out
        while not o[2] and sim._h.k == k:
            o = sim.step(a.act(m, o[0], o[1], "full"))
        meal = next((e for e in sim._log if e["type"] == "fruit" and e["k"] == k), None)
        data[name] = [meal["kind"], int(meal["change"] > 0)] if meal else [None, 0]
    return data


def life(m, seed, regime, mode, live):
    world = SocialWorld(regime)
    out = world.reset(seed)
    actor = Body()
    pair = None
    view = None
    if live:
        import mujoco.viewer

        view = mujoco.viewer.launch_passive(
            MODEL, world.data, show_left_ui=False, show_right_ui=False
        )
        view.cam.distance = 5.5
        view.cam.elevation = -65
    try:
        while not out[2]:
            if regime == "random" and mode == "full" and pair is None:
                h = world._h
                if (
                    h.tick > 300
                    and h.phase == "gap"
                    and h.left == GAP
                    and world._present(h.k)
                ):
                    pair = branches(world, out, actor, m)
            out = world.step(actor.act(m, out[0], out[1], mode))
            if view and view.is_running() and world._h.tick < 500:
                view.sync()
                time.sleep(0.012)
    finally:
        if view:
            view.close()
    row = tally(world)
    if actor.errors:
        row["errors"] = len(actor.errors)
        row["own_loss"], row["other_loss"] = np.sum(actor.errors, 0).tolist()
    return row, pair


@t.no_grad()
def run(seed, direct=False, live=False, closed=False):
    t.set_num_threads(1)
    m = Agent(direct)
    m.closed = closed
    prefix = "closed" if closed else "social"
    m.load_state_dict(
        t.load(f"runs/{prefix}_{seed}_{int(direct)}.pt", weights_only=True)
    )
    if not direct:
        m.peer = Agent()
        m.peer.load_state_dict(
            t.load(f"runs/{prefix}_{3 - seed}_0.pt", weights_only=True)
        )
    root = Path("results/social_closed" if closed else "results/social_corrected")
    root.mkdir(exist_ok=True)
    data = {}
    for mode in (
        ["full"]
        if direct
        else ["full", "exchange", "base", "stale"] + (["color"] if closed else [])
    ):
        for r in (
            ["random", "able", "independent", "alone", "masked", "scrambled"]
            if mode == "full"
            else ["random", "independent"]
        ):
            rows, pairs = zip(
                *(
                    life(
                        m,
                        DEV_FIRST + i,
                        r,
                        mode,
                        live and i == 0 and mode == "full" and r == "random",
                    )
                    for i in range(32)
                )
            )
            row = pool(rows)
            data[mode + "_" + r] = row
            data["raw_" + mode + "_" + r] = rows
            if mode == "full" and r == "random":
                data["pairs"] = pairs
            print(
                seed,
                direct,
                mode,
                r,
                [
                    round(row[k] / max(1, row[j]), 3)
                    for k, j in (
                        ("shown_good", "shown"),
                        ("unshown_good", "unshown"),
                        ("saw_fail_avoided", "saw_fail"),
                        ("timeout", "episodes"),
                    )
                ],
                flush=True,
            )
            (root / f"{seed}_{int(direct)}.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run(int(sys.argv[1]), "--direct" in sys.argv, "--live" in sys.argv)
