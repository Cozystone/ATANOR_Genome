"""Micro world for the second wall: the outcome of a command arrives many ticks later. Development seeds only.

    python -m experiments.core.delay world          # ceiling and floor of the world, no learner
    python -m experiments.core.delay                # three wirings of forecast -> choice, six initialisations

World. A body on a line, pushed by one force per tick; it has speed, so stopping must be prepared.
Food stands at a distance of 1..2. Resting on it (close and slow) for two ticks feeds; then new food appears.
Every tick drains the store; at zero the life ends. The next tick's body change is the same for every command
unless the body is already on the food, so a one-tick judge has nothing to rank.
The learner gets (distance to food, own speed, store, last command) and nothing else.
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch as t
from torch import nn

LIFE, DRAIN, MEAL, START = 200, 0.012, 0.30, 0.5
NEAR, SLOW, DWELL = 0.15, 0.30, 2
GAMMA, CANDIDATES, AHEAD, SCALE, WIDTH, CHUNK = 0.9, 16, 6, 10.0, 16, 32
OUT = Path(__file__).with_name("out")
SURPRISE = False


class Line:
    def reset(self, seed):
        self.rng = np.random.default_rng([int(seed), 3])
        self.v, self.store, self.tick, self.on, self.u = 0.0, START, 0, 0, 0.0
        self.meals = 0
        self.place()
        return self.sense()

    def place(self):
        self.d = float(self.rng.choice((-1, 1)) * self.rng.uniform(1, 2))

    def sense(self):
        return np.array([self.d, self.v, self.store, self.u], np.float32)

    def step(self, u):
        self.u = float(np.clip(u, -1, 1))
        self.v = 0.8 * self.v + 0.3 * self.u
        self.d = float(np.clip(self.d - 0.2 * self.v, -3, 3))
        self.tick += 1
        self.store -= DRAIN
        self.on = self.on + 1 if abs(self.d) < NEAR and abs(self.v) < SLOW else 0
        if self.on >= DWELL:
            self.store, self.on = min(1.0, self.store + MEAL), 0
            self.meals += 1
            self.place()
        done = self.store <= 0 or self.tick >= LIFE
        return self.sense(), done


def script(x):
    return float(np.clip(4 * x[0] - 3 * x[1], -1, 1))


def world_check(n=256):
    out = {}
    for name in ("script", "random", "still", "toward"):
        meals, lived = [], 0
        for s in range(n):
            w = Line()
            x, done = w.reset(970000 + s), False
            rng = np.random.default_rng(s)
            while not done:
                u = dict(script=lambda: script(x), random=lambda: rng.uniform(-1, 1), still=lambda: 0.0,
                         toward=lambda: float(np.sign(x[0])))[name]()
                x, done = w.step(u)
            meals.append(w.meals)
            lived += w.store > 0
        out[name] = dict(meals_per_life=float(np.mean(meals)), survived=int(lived), lives=n)
    # how often can any command change the body within one tick, from states met under random commands?
    hit = total = 0
    for s in range(32):
        w = Line()
        x, done = w.reset(971000 + s), False
        rng = np.random.default_rng(s)
        while not done:
            gains = []
            for u in np.linspace(-1, 1, 16):
                c = Line()
                c.__dict__.update({k: v for k, v in w.__dict__.items() if k != "rng"})
                c.rng = np.random.default_rng(0)
                before = c.meals
                c.step(u)
                gains.append(c.meals - before)
            hit += max(gains) != min(gains)
            total += 1
            x, done = w.step(rng.uniform(-1, 1))
    out["one_tick_decidable"] = [int(hit), int(total)]
    return out


def whole(store):
    return 1 - (1 - store) ** 2


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(4, WIDTH)
        self.mix = nn.Linear(WIDTH + 1, 24)
        self.next = nn.Linear(24, 3)          # change of distance, speed, store
        self.far_u = nn.Linear(24, 1)         # wiring "direct": far share of (state, command)
        self.far = nn.Linear(WIDTH, 1)        # wirings "one", "hold", "habit": far share of a state
        self.act = nn.Linear(WIDTH, 2)        # wiring "habit": the command itself, as a mean and a spread

    def read(self, h, u):
        z = t.tanh(self.mix(t.cat((h, u), -1)))
        return self.next(z), self.far_u(z).squeeze(-1)


class Being:
    """One state, reads from it, one pass over each lived life. wire: direct | one | hold."""

    def __init__(self, seed, wire):
        t.manual_seed(seed)
        self.net, self.wire = Net(), wire
        self.opt = t.optim.Adam(self.net.parameters(), lr=1e-3)
        self.rng = np.random.default_rng([seed, 1])
        self.err, self.mode, self.learn, self.blind = 1.0, "own", True, False
        self.surprise = SURPRISE
        self.use_next = True
        self.begin()

    def begin(self):
        self.h = t.zeros(1, WIDTH)
        self.xs, self.us = [], []

    @t.no_grad()
    def scores(self, x, u):
        h = self.h.expand(len(u), -1)
        if self.wire == "direct":
            return self.net.read(h, u)[1]
        z = t.as_tensor(x[None]).repeat(len(u), 1)
        total = t.zeros(len(u))
        for k in range(1 if self.wire == "one" else AHEAD):
            step, _ = self.net.read(h, u)
            if self.blind:
                step = t.zeros_like(step)
            new = t.cat((z[:, :3] + step, u), 1)                  # its own command is known, not forecast
            total += GAMMA ** k * SCALE * (whole(new[:, 2]) - whole(z[:, 2]))
            z = new
            h = self.net.cell(z, h)
        return total + GAMMA ** (1 if self.wire == "one" else AHEAD) * self.net.far(h).squeeze(-1)

    def command(self, h):
        m, s = self.net.act(h).unbind(-1)
        return t.tanh(m), 0.1 + 0.9 * t.sigmoid(s)

    @t.no_grad()
    def decide(self, x):
        seen = x.copy()
        if self.mode == "mirror":
            seen[0] = -seen[0]                                    # control: the food is shown on the other side
        self.h = self.net.cell(t.as_tensor(seen[None]), self.h)
        if self.wire == "habit" and self.mode != "random":
            mean, spread = self.command(self.h)
            pick = float(mean + spread * self.rng.normal()) if self.learn or self.mode != "calm" else float(mean)
            if self.learn:
                self.xs.append(x), self.us.append(pick)
            return pick
        u = self.rng.uniform(-1, 1, CANDIDATES).astype(np.float32)
        if self.mode == "random":
            return float(u[0])
        q = self.scores(x, t.as_tensor(u[:, None])).numpy().astype(float)
        if self.mode == "shuffle":
            q = np.roll(q, CANDIDATES // 2)
        pick = float(u[int(np.argmax(q + self.err ** 0.5 * self.rng.gumbel(size=CANDIDATES)))])
        if self.learn:
            self.xs.append(x), self.us.append(pick)
        return pick

    def end(self, last):
        if not self.learn or len(self.xs) < 2:
            return
        x = np.array(self.xs + [last], np.float32)
        u = t.as_tensor(np.array(self.us, np.float32)[:, None])
        w = whole(x[1:, 2]) - whole(x[:-1, 2])
        g, run = np.zeros(len(w)), 0.0
        for i in range(len(w) - 1, -1, -1):                       # what was really lived from each tick on
            run = w[i] + GAMMA * run
            g[i] = run
        d, g = t.as_tensor(x[1:, :3] - x[:-1, :3]), t.as_tensor(SCALE * g, dtype=t.float32)
        scale = t.tensor([0.02, 0.02, 0.002])
        h = t.zeros(1, WIDTH)
        for a in range(0, len(u), CHUNK):
            hs = []
            for i in range(a, min(a + CHUNK, len(u))):
                h = self.net.cell(t.as_tensor(x[i:i + 1]), h)
                hs.append(h)
            b, hh = a + len(hs), t.cat(hs)
            nxt, far_u = self.net.read(hh, u[a:b])
            far = far_u if self.wire == "direct" else self.net.far(hh).squeeze(-1)
            e = far - g[a:b]
            e_far = e.square().mean()
            if self.surprise:                                    # learn from each tick by how much it surprised
                w = e.detach().abs() + 1e-6
                fit = (w * e.square()).sum() / w.sum()
            else:
                fit = e_far
            loss = fit + (((nxt - d[a:b]).square() / scale).mean() if self.use_next else 0.0)
            if self.wire == "habit":                             # better than foreseen -> more of that command there
                mean, spread = self.command(hh)
                logp = -0.5 * ((u[a:b, 0] - mean) / spread) ** 2 - t.log(spread)
                better = (-e.detach()) / (self.err ** 0.5 + 1e-6)
                loss = loss - (better * logp).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            self.err += 0.01 * (float(e_far.detach()) - self.err)
            h = h.detach()


def live(being, seed):
    w = Line()
    x, done = w.reset(seed), False
    being.begin()
    while not done:
        x, done = w.step(being.decide(x))
    being.end(x)
    return w.meals, int(w.store > 0)


def read(being, mode, blind=False, n=128):
    keep = being.mode, being.learn, being.blind
    being.mode, being.learn, being.blind = mode, False, blind
    rows = [live(being, 990000 + s) for s in range(n)]
    being.mode, being.learn, being.blind = keep
    return dict(meals_per_life=float(np.mean([r[0] for r in rows])), survived=int(sum(r[1] for r in rows)), lives=n)


def grow(seed, wire, lives):
    being = Being(seed, wire)
    curve = []
    for i in range(lives):
        m, _ = live(being, 980000 + seed * 10000 + i)
        curve.append(m)
    row = dict(curve=[float(np.mean(curve[a:a + 250])) for a in range(0, lives, 250)], err=being.err,
               own=read(being, "own"), shuffle=read(being, "shuffle"), random=read(being, "random"))
    if wire != "direct":
        row["blind"] = read(being, "own", blind=True)
    return row


if __name__ == "__main__":
    t.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if "world" in sys.argv:
        out = world_check()
        (OUT / "delay_world.json").write_text(json.dumps(out, indent=1) + chr(10))
        print(json.dumps(out, indent=1))
    else:
        lives = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1500
        out = {}
        for wire in ("direct", "one", "hold"):
            out[wire] = {}
            for seed in range(1, 7):
                out[wire][seed] = grow(seed, wire, lives)
                r = out[wire][seed]
                print(wire, seed, "curve", [round(v, 2) for v in r["curve"]], "own", round(r["own"]["meals_per_life"], 2),
                      r["own"]["survived"], "shuffle", round(r["shuffle"]["meals_per_life"], 2), "random",
                      round(r["random"]["meals_per_life"], 2),
                      "blind " + str(round(r["blind"]["meals_per_life"], 2)) if "blind" in r else "", flush=True)
        (OUT / "delay.json").write_text(json.dumps(out, indent=1) + chr(10))
