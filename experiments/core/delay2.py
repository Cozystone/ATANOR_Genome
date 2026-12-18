"""Stage 2b on the line world (experiments/core/delay.py): many small steps toward an outcome that comes late.

    python -m experiments.core.delay2 one trace 1        # arm, seed -> learning curve and held read
    python -m experiments.core.delay2                    # screening: trace against no trace, six initialisations

Design by Astra (workroom #86); an off-the-shelf rule, named as such: an actor and a critic on one shared state,
with an eligibility trace on the action read only.
  state   h = GRU(observation, h)                 observation = distance to food, own speed, store, last command
  act     one draw a ~ N(mean(h), spread(h))      no candidates, no search, no score table
  judge   delta = change of own wholeness + GAMMA * V(h') - V(h)      (V' = 0 when the life ends)
  learn   trace <- GAMMA * trace + grad log p(a | h)                  on the action read's weights only
          action read += RATE * delta * trace ; V is pulled by the same delta
Control arm "now": the trace is only the current term (no credit to earlier commands).
Reward is the change of the being's own wholeness and nothing else. No direction, no braking order, no food bonus.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from .delay import Line, whole, script

GAMMA, SCALE, WIDTH, RATE = 0.9, 10.0, 16, 3e-3
LIMIT = False
LINES = dict(meals=7.2, survived=64)
OUT = Path(__file__).with_name("out")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(4, WIDTH)
        self.value = nn.Linear(WIDTH, 1)
        self.act = nn.Linear(WIDTH, 2)

    def command(self, h):
        m, s = self.act(h).unbind(-1)
        return t.tanh(m), 0.1 + 0.9 * t.sigmoid(s)


class Being:
    def __init__(self, seed, arm):
        t.manual_seed(seed)
        self.net, self.arm = Net(), arm
        self.keep = GAMMA if arm == "trace" else 0.0
        self.slow = t.optim.Adam(list(self.net.cell.parameters()) + list(self.net.value.parameters()), lr=1e-3)
        self.rng = np.random.default_rng([seed, 1])
        self.learn, self.mode = True, "own"
        self.jump, self.spread = 0.0, 1.0
        self.begin()

    def begin(self):
        self.h = t.zeros(1, WIDTH)
        self.trace = [t.zeros_like(p) for p in self.net.act.parameters()]
        self.last = None

    def decide(self, x):
        seen = x.copy()
        if self.mode == "mirror":
            seen[0] = -seen[0]
        if self.mode == "random":
            return float(self.rng.uniform(-1, 1))
        h = self.net.cell(t.as_tensor(seen[None]), self.h.detach())
        mean, spread = self.net.command(h.detach())
        a = float(mean) + float(spread) * self.rng.normal() if self.learn else float(mean)
        if self.learn:
            self.settle(float(whole(x[2])), h, False)
            logp = -0.5 * ((a - mean) / spread) ** 2 - t.log(spread)
            grads = t.autograd.grad(logp.sum(), list(self.net.act.parameters()))
            self.trace = [self.keep * e + g for e, g in zip(self.trace, grads)]
            self.last = (h, float(whole(x[2])))
        self.h = h
        return a

    def settle(self, now, h, ended):
        """Judge the last command by what followed, and learn from it."""
        if self.last is None:
            return
        h0, was = self.last
        v0 = self.net.value(h0).squeeze()
        v1 = 0.0 if ended else float(self.net.value(h.detach()).squeeze())
        delta = SCALE * (now - was) + GAMMA * v1 - float(v0)
        self.slow.zero_grad(set_to_none=True)
        (-delta * v0).backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.slow.step()
        with t.no_grad():
            before = self.net.command(h0.detach())
            moves = [RATE * delta * e.clamp(-10, 10) for e in self.trace]
            if LIMIT:                                          # Astra (#96): one update may not move the mean, for this
                w, b = moves                                   # very state, further than the spread it had
                shift = float(w[0] @ h0.detach().squeeze(0) + b[0])
                scale = 1 / (1 + (shift / float(before[1])) ** 2) ** 0.5
                moves = [m * scale for m in moves]
            for p, m in zip(self.net.act.parameters(), moves):
                p += m
            after = self.net.command(h0.detach())             # how far one update moved the command for the same state
            self.jump = max(self.jump, float((after[0] - before[0]) ** 2 / (2 * before[1] ** 2)))
            self.spread += 0.001 * (float(before[1]) - self.spread)

    def end(self, x, dead):
        if self.learn:
            self.settle(0.0 if dead else float(whole(x[2])), self.h, True)


def live(being, seed):
    w = Line()
    x, done = w.reset(seed), False
    being.begin()
    while not done:
        x, done = w.step(being.decide(x))
    being.end(x, w.store <= 0)
    return w.meals, int(w.store > 0)


def read(being, mode, n=128):
    keep = being.mode, being.learn
    being.mode, being.learn = mode, False
    rows = [live(being, 990000 + s) for s in range(n)]
    being.mode, being.learn = keep
    return dict(meals=float(np.mean([r[0] for r in rows])), survived=int(sum(r[1] for r in rows)), lives=n)


def grow(job):
    global LIMIT
    arm, seed, lives = job
    LIMIT = arm.endswith("+limit")
    arm = arm.replace("+limit", "")
    t.set_num_threads(1)
    t0, being, curve, block, jumps, spreads = time.time(), Being(seed, arm), [], [], [], []
    for i in range(lives):
        block.append(live(being, 980000 + seed * 100000 + i)[0])
        if len(block) == lives // 12:
            curve.append(round(float(np.mean(block)), 2))
            jumps.append(round(being.jump, 4))
            spreads.append(round(being.spread, 3))
            being.jump, block = 0.0, []
    row = dict(arm=job[0], seed=seed, lives=lives, curve=curve, jumps=jumps, spreads=spreads, best=max(curve), own=read(being, "own"), mirror=read(being, "mirror"),
               random=read(being, "random"), seconds=round(time.time() - t0))
    row["ok"] = row["own"]["meals"] >= LINES["meals"] and row["own"]["survived"] >= LINES["survived"]
    return row


def show(r):
    return (f"{r['arm']:11s} seed {r['seed']} {'PASS' if r['ok'] else 'fail'} | held meals {r['own']['meals']:.2f} survived "
            f"{r['own']['survived']}/128 | mirrored {r['mirror']['meals']:.2f} | random {r['random']['meals']:.2f} | "
            f"curve {r['curve']} | spread {r['spreads']} | largest shift {r['jumps']} | {r['seconds']}s")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:2] == ["one"]:
        lives = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
        print(show(grow((sys.argv[2], int(sys.argv[3]), lives))))
    else:
        lives = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
        arms = ("trace+limit", "now+limit") if "limit" in sys.argv else ("trace", "now")
        jobs = [(arm, s, lives) for arm in arms for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = []
            for r in pool.map(grow, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / ("delay2_screen_limit.json" if "limit" in sys.argv else "delay2_screen.json")).write_text(json.dumps(rows, indent=1) + chr(10))
        for arm in arms:
            sel = [r for r in rows if r["arm"] == arm]
            print(arm, "passed", sum(r["ok"] for r in sel), "/ 6", "mean held meals",
                  round(float(np.mean([r["own"]["meals"] for r in sel])), 2))
